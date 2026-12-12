"""The numbers `theory/shock.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_shock_worked_example():
    """The Theory's worked example: the default 10 g, 100 ms half-sine at Q = 10, its velocity change, the
    spectrum's impulse end, its peak and its stiff end, and the softest oscillator's stretch."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.shock import G, Pulse, Shape
    from vib_tutorial.course.shock_trials import OPENING, _peak_srs
    from vib_tutorial.view_models.shock import resolve

    t = resolve(OPENING, ChainSystem.uniform(4))
    assert (t.shape, t.peak, t.duration, t.q) == (Shape.HALF_SINE, 10.0, 100.0, 10.0)
    A, T = 10 * G, t.duration / 1e3
    assert T == quoted("shock", "0.1")
    assert A == pytest.approx(quoted("shock", "98.1"), abs=0.05)
    dv = 2 * A * T / math.pi
    assert dv == pytest.approx(quoted("shock", "6.24"), abs=0.005)
    p = Pulse()
    low, top = quoted("shock", "0.2"), quoted("shock", "8.25")
    assert low * T == pytest.approx(quoted("shock", "0.02")) and top * T == pytest.approx(quoted("shock", "0.825"))
    srs = _peak_srs(p, np.array([low, top, 500.0]))
    f = np.linspace(7.5, 9.0, 151)
    assert f[np.argmax(_peak_srs(p, f))] == pytest.approx(top, abs=0.05)  # the spectrum's peak
    assert 2 * math.pi * 0.2 * 6.24 == pytest.approx(quoted("shock", "7.84"), abs=0.005)
    assert 7.84 / G == pytest.approx(quoted("shock", "0.80"), abs=0.005)
    assert srs[0] == pytest.approx(quoted("shock", "0.74"), abs=0.005)
    assert srs[1] == pytest.approx(quoted("shock", "16.5"), abs=0.05)
    assert srs[1] / 10 == pytest.approx(quoted("shock", "1.65"), abs=0.005)
    assert srs[2] == pytest.approx(quoted("shock", "10.0"), abs=0.05)
    assert 6.24 / (2 * math.pi * 0.2) == pytest.approx(quoted("shock", "4.97"), abs=0.005)
    assert srs[0] * G / (2 * math.pi * low) ** 2 == pytest.approx(
        quoted("shock", "4.6"), abs=0.05
    )  # the damped stretch


def test_earthquake_worked_example():
    """The Theory's earthquake worked example: the five-story building on the Design tab's spectrum, its drift,
    behavior factor, a soft story and base isolation, by CQC."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.seismic import Design, G, Rule, building, combine, correlation, design_sa, modal

    d = Design()
    S, TB, TC, TD = d.corners
    assert (S, TB, TC) == (quoted("shock", "1.15"), quoted("shock", "0.2"), quoted("shock", "0.6"))
    assert (TD, d.eta) == (2.0, 1.0)
    assert 100 * d.zeta == quoted("shock", "5 %")
    assert d.pga_g == quoted("shock", "0.3")
    plateau = quoted("shock", "2.5") * d.eta * d.pga_g * S
    assert plateau == pytest.approx(quoted("shock", "0.8625"), abs=1e-12)
    assert float(design_sa(d, np.array([0.4]))[0]) / G == pytest.approx(plateau)  # on the plateau
    m = modal(building(5), d)
    w1 = 2 * math.sqrt(500) * math.sin(math.pi / 22)
    assert w1 == pytest.approx(6.36, abs=0.005) and 2 * math.pi / w1 == pytest.approx(m.T[0], rel=1e-9)
    assert m.T[0] == pytest.approx(quoted("shock", "0.987"), abs=5e-4)
    assert 0.8625 * 0.6 / 0.987 == pytest.approx(quoted("shock", "0.524"), abs=5e-4)
    assert m.sa[0] / 9.81 == pytest.approx(quoted("shock", "0.524"), abs=5e-4)
    assert m.mass_share[0] == pytest.approx(quoted("shock", "88.0 %") / 100, abs=5e-4)
    assert m.mass_share[0] * 50 == pytest.approx(quoted("shock", "44.0"), abs=0.05)  # t, of the 50 t
    assert 44.0e3 * 0.524 * 9.81 == pytest.approx(226e3, abs=500)
    assert abs(m.base_shear[0]) == pytest.approx(226e3, abs=500)
    assert (m.T[1], m.mass_share[1], abs(m.base_shear[1])) == pytest.approx(
        (quoted("shock", "0.338"), quoted("shock", "8.7 %") / 100, 37e3), rel=0.01
    )
    rho = correlation(m.f, d.zeta)
    assert float(combine(m.shear, Rule.CQC, rho)[0]) == pytest.approx(230e3, abs=500)
    assert float(combine(m.shear, Rule.ABS, rho)[0]) == pytest.approx(277e3, abs=500)
    sd = m.sa[0] / (2 * math.pi * m.f[0]) ** 2
    assert (sd, m.gamma[0] * m.phi[-1, 0]) == pytest.approx((0.127, quoted("shock", "1.25")), abs=5e-3)
    drift = combine(m.drift, Rule.CQC, rho)
    assert float(combine(m.displacement, Rule.CQC, rho)[-1]) == pytest.approx(0.159, abs=5e-4)
    assert drift[0] == pytest.approx(0.046, abs=5e-4)
    assert drift[0] / 3 == pytest.approx(quoted("shock", "1.5 %") / 100, abs=5e-4)
    nu = quoted("shock", "0.5")
    assert nu * drift[0] / 3 == pytest.approx(quoted("shock", "0.77 %") / 100, abs=5e-5)
    # within the limit for partitions that don't feel it (0.010h), not for brittle (0.005h) or ductile (0.0075h) ones
    assert quoted("shock", "0.005") < quoted("shock", "0.0075") < nu * drift[0] / 3 < quoted("shock", "0.010")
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
    di = Design(zeta=quoted("shock", "15 %") / 100)
    mi = modal(iso, di)
    ri = correlation(mi.f, di.zeta)
    assert (mi.T[0], di.eta, mi.mass_share[0]) == pytest.approx(
        (quoted("shock", "2.94"), quoted("shock", "0.71"), 0.998), abs=5e-3
    )
    assert mi.T[0] > TD
    shear = combine(mi.shear, Rule.CQC, ri)
    drift_i = combine(mi.drift, Rule.CQC, ri)
    assert shear[1] == pytest.approx(42e3, abs=500) and max(drift_i[1:]) == pytest.approx(0.008, abs=5e-4)
    assert float(combine(mi.displacement, Rule.CQC, ri)[0]) == pytest.approx(0.166, abs=5e-4)


def test_the_row_and_the_bearings():
    """The row's oscillator nearest the half-sine's peak, and the page's bearings (`On bearings`)."""
    from vib_tutorial.view_models.live_shock import Shot, row
    from vib_tutorial.view_models.shock import BEARINGS

    f = row(Shot())
    assert f[np.argmin(abs(f - 8.25))] == pytest.approx(quoted("shock", "8.11"), abs=0.005)
    assert BEARINGS[0] == quoted("shock", "6 %") / 100 and BEARINGS[1] == quoted("shock", "15 %") / 100
