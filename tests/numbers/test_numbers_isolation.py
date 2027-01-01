"""The numbers `theory/isolation.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_isolation_trials():
    from vib_tutorial.core.isolation import Isolator, Mount, deflection_for

    soft = Isolator()
    X, floor, T = soft.at_speed()
    assert soft.natural_hz == pytest.approx(7.05, abs=0.005)
    assert float(soft.force_at(25.0)) == pytest.approx(247, abs=0.5) and floor == pytest.approx(23, abs=0.5)
    assert T == pytest.approx(0.09, abs=0.005) and 20 * np.log10(T) == pytest.approx(-21, abs=0.5)
    assert X == pytest.approx(109e-6, abs=0.5e-6)
    assert deflection_for(25.0, 0.9) == pytest.approx(4.37e-3, abs=5e-6)
    stiff = Isolator(deflection=3e-4)
    assert stiff.natural_hz == pytest.approx(28.8, abs=0.05) and stiff.at_speed()[2] == pytest.approx(3.9, abs=0.05)
    assert Isolator(zeta=0.3).at_speed()[2] == pytest.approx(0.20, abs=0.005)
    assert (soft.natural_hz / soft.speed_hz) ** 2 == pytest.approx(1 / 12, abs=0.005)
    f = np.linspace(1, 30, 20001)
    relax = Isolator(zeta=0.3, mount=Mount.RELAXATION, rpm=3000)
    plain = Isolator(zeta=0.3, rpm=3000)
    assert relax.transmissibility(f).max() == pytest.approx(2.1, abs=0.05)
    assert plain.transmissibility(f).max() == pytest.approx(2.0, abs=0.05)
    assert (relax.at_speed()[2], plain.at_speed()[2]) == pytest.approx((0.070, 0.088), abs=0.0005)
    fast = (Isolator(zeta=0.3, mount=Mount.RELAXATION, rpm=6000), Isolator(zeta=0.3, rpm=6000))
    assert [i.at_speed()[2] for i in fast] == pytest.approx([0.019, 0.043], abs=0.0005)
    assert Isolator(mount=Mount.TWO_STAGE).at_speed()[2] == pytest.approx(0.038, abs=0.0005)
    assert Isolator(mount=Mount.TWO_STAGE, rpm=3000).at_speed()[2] == pytest.approx(0.002, abs=0.0005)
    assert Isolator(rpm=3000).at_speed()[2] == pytest.approx(0.025, abs=0.0005)
    assert Isolator(block=300).at_speed()[0] == pytest.approx(27e-6, abs=0.5e-6)
    # The floor shakes instead: ±0.1 mm at 25 Hz moves the machine ±9.16 µm, T = 0.0916 (the force's share)
    from vib_tutorial.view_models.live_isolation import FLOOR_AMPLITUDE

    assert FLOOR_AMPLITUDE == 0.1e-3 and soft.speed_hz == 25.0
    assert FLOOR_AMPLITUDE * T == pytest.approx(9.16e-6, abs=0.005e-6) and T == pytest.approx(0.0916, abs=5e-5)


def test_isolation_worked_example():
    """The figures Vibration isolation's worked example quotes, on the page's defaults, from the rounded
    numbers it shows too; and the base-motion and hysteretic transmissibilities its notes give."""
    from vib_tutorial.core.isolation import G, Isolator, start_up

    iso = Isolator()
    assert (iso.mass, iso.rpm, iso.unbalance) == (100.0, 1500.0, 0.01)
    assert (iso.deflection, iso.zeta) == (quoted("isolation", "0.005"), quoted("isolation", "0.05"))
    assert G == pytest.approx(quoted("isolation", "9.807"), abs=0.0005)
    assert iso.stiffness == pytest.approx(196_100, abs=50) and 100 * 9.807 / 0.005 == pytest.approx(196_100, abs=50)
    assert iso.natural_hz == pytest.approx(quoted("isolation", "7.048"), abs=0.0005)
    assert 15.76 / math.sqrt(5) == pytest.approx(quoted("isolation", "7.048"), abs=0.0005)
    assert 60 * iso.natural_hz == pytest.approx(423, abs=0.5)
    assert iso.damping == pytest.approx(quoted("isolation", "442.9"), abs=0.05)
    assert math.sqrt(G / 0.001) / (2 * math.pi) == pytest.approx(quoted("isolation", "15.76"), abs=0.005)
    assert 2 * math.pi * 25 == pytest.approx(quoted("isolation", "157.08"), abs=0.005)
    F = float(iso.force_at(25.0))
    assert F == pytest.approx(quoted("isolation", "246.7"), abs=0.05)
    assert 0.01 * 157.08**2 == pytest.approx(quoted("isolation", "246.7"), abs=0.05)
    r = 25 / iso.natural_hz
    assert r == pytest.approx(quoted("isolation", "3.547"), abs=0.0005)
    assert 25 / 7.048 == pytest.approx(quoted("isolation", "3.547"), abs=0.0005)
    assert 3.547**2 == pytest.approx(quoted("isolation", "12.58"), abs=0.005)
    assert 0.1 * 3.547 == pytest.approx(quoted("isolation", "0.3547"))
    assert math.sqrt(1 + 0.3547**2) == pytest.approx(1.0610, abs=0.00005)
    assert 1 - r**2 == pytest.approx(-quoted("isolation", "11.58"), abs=0.005)
    assert math.hypot(11.58, 0.3547) == pytest.approx(quoted("isolation", "11.585"), abs=0.0005)
    assert 1.0610 / 11.585 == pytest.approx(quoted("isolation", "0.0916"), abs=0.00005)
    X, floor, T = iso.at_speed()
    assert T == pytest.approx(quoted("isolation", "0.0916"), abs=0.00005)
    assert floor == pytest.approx(quoted("isolation", "22.6"), abs=0.05)
    assert 246.7 * 0.0916 == pytest.approx(quoted("isolation", "22.6"), abs=0.05)
    assert 100 * (1 - T) == pytest.approx(quoted("isolation", "90.8 %"), abs=0.05)
    assert 20 * math.log10(0.0916) == pytest.approx(-quoted("isolation", "20.8"), abs=0.05)
    assert X * 1e6 == pytest.approx(109, abs=0.5) and 100 * 12.58 / 11.585 == pytest.approx(109, abs=0.5)
    assert (iso.natural_hz / 25) ** 2 == pytest.approx(quoted("isolation", "0.0795"), abs=0.00005)
    assert (7.048 / 25) ** 2 * 246.7 == pytest.approx(quoted("isolation", "19.6"), abs=0.05)
    assert 19.6 / 0.1 == pytest.approx(196)
    s = start_up(iso, 2.0, 1.0)
    assert np.abs(s.floor[s.t <= 2.0]).max() == pytest.approx(111, abs=0.5)
    # the static-deflection examples and 90 % isolation
    for mm, hz in ((1, quoted("isolation", "15.8")), (5, 7.0), (25, quoted("isolation", "3.2"))):
        assert Isolator(deflection=mm * 1e-3).natural_hz == pytest.approx(hz, abs=0.05)
    T = 1 - quoted("isolation", "90 %") / 100
    assert T == pytest.approx(quoted("isolation", "0.1")) and 1 + 1 / T == pytest.approx(11)
    assert math.sqrt(11) == pytest.approx(quoted("isolation", "3.3"), abs=0.05)
    assert 25 / math.sqrt(11) == pytest.approx(quoted("isolation", "7.5"), abs=0.05)
    assert (15.76 / 7.54) ** 2 == pytest.approx(quoted("isolation", "4.4"), abs=0.05)
    # base motion: M x'' + c x' + k x = k y + c y' passes |X|/|Y| = T
    k, c, M = iso.stiffness, iso.damping, iso.mass
    for f in (2.0, 7.0, 25.0, 80.0):
        w = 2 * math.pi * f
        assert abs((k + 1j * w * c) / (k - w * w * M + 1j * w * c)) == pytest.approx(
            float(iso.transmissibility(np.array([f]))[0])
        )
    # far above resonance: √(1 + (2ζr)²)/r², 2ζ/r once 2ζr ≫ 1; a hysteretic mount keeps falling as 1/r²
    # 2ζ/r from r ≫ 1/2ζ: about 10 f_n up at ζ = 0.05, 2 f_n at ζ = 0.3
    assert 1 / (2 * iso.zeta) == pytest.approx(10) and 1 / (2 * quoted("isolation", "0.3")) == pytest.approx(2, abs=0.4)
    for r in (30.0, 300.0):
        f = r * iso.natural_hz
        assert float(iso.transmissibility(np.array([f]))[0]) == pytest.approx(
            math.sqrt(1 + (2 * iso.zeta * r) ** 2) / r**2, rel=2e-3
        )
    assert math.sqrt(1 + 30.0**2) / 300**2 == pytest.approx(0.1 / 300, rel=1e-3)
    eta, r = 0.1, 30.0
    hyst = abs((1 + 1j * eta) / (1 - r * r + 1j * eta))
    assert hyst == pytest.approx(math.sqrt(1 + eta**2) / math.hypot(1 - r * r, eta))
    assert hyst * r * r == pytest.approx(1, abs=0.01)
    # the machine's motion tends to m_e e/M
    assert Isolator(rpm=60 * 50 * iso.natural_hz).at_speed()[0] == pytest.approx(
        quoted("isolation", "0.01") / 100, rel=1e-3
    )


def test_isolation_two_stages_block_and_surge():
    """Two stages on the page's machine (μ = 0.5, each stage sagging 5 mm) against one stage sagging 5 or 10 mm;
    a 200 kg inertia block; and a mount whose springs weigh 2 kg, as a uniform bar."""
    import numpy as np

    from vib_tutorial.core.isolation import Isolator, Mount

    two = Isolator(mount=Mount.TWO_STAGE)
    mu = two.stage_mass
    assert mu == quoted("isolation", "0.5")
    # the two resonances, from the formula and from the model's own matrices
    fn = two.natural_hz
    roots = [(1 + mu + s * math.sqrt(1 + mu)) / mu for s in (-1, 1)]
    M, _, K = two._two_stage()
    modes = np.sort(np.sqrt(np.linalg.eigvals(np.linalg.solve(M, K)).real)) / (2 * math.pi)
    assert modes == pytest.approx([fn * math.sqrt(q) for q in roots])
    assert [round(f, 2) for f in modes] == [quoted("isolation", "5.23"), quoted("isolation", "16.45")]
    # the undamped formula against the model, and the far-off asymptote
    r = 25 / fn
    undamped = Isolator(mount=Mount.TWO_STAGE, zeta=0.0).transmissibility(np.array([25.0]))[0]
    assert undamped == pytest.approx((1 + mu) / abs(mu * r**4 - 2 * (1 + mu) * r**2 + 1 + mu))
    far = Isolator(mount=Mount.TWO_STAGE, zeta=0.0).transmissibility(np.array([2000.0]))[0]
    assert far == pytest.approx((1 + mu) / (mu * (2000 / fn) ** 4), rel=1e-3)
    f = np.array([25.0, 100.0])
    t2, t10, t5 = (i.transmissibility(f) for i in (two, Isolator(deflection=0.010), Isolator()))
    assert round(100 * t2[0], 2) == quoted("isolation", "3.80 %")
    assert round(100 * t10[0], 2) == quoted("isolation", "4.63 %")
    assert round(100 * t5[0], 2) == quoted("isolation", "9.16 %")
    assert round(100 * t2[1], 3) == quoted("isolation", "0.023 %")
    assert round(100 * t10[1], 2) == quoted("isolation", "0.56 %")
    assert round(t10[1] / t2[1]) == 24
    # an inertia block of 200 kg: a third of the motion, the same floor force
    iso, block = Isolator(), Isolator(block=200.0)

    def x(i: Isolator) -> float:
        return abs(i.response(np.array([25.0]))[0][0]) * float(i.force_at(25.0))

    assert round(1e6 * x(iso)) == 109 and round(1e6 * x(block)) == 36
    assert float(block.force_at(25.0)) * block.transmissibility(np.array([25.0]))[0] == pytest.approx(22.6, abs=0.05)
    # surge: 2 kg of spring under the 100 kg machine
    k, ms = iso.stiffness, 2.0
    fs = 0.5 * math.sqrt(k / ms)
    assert fs == pytest.approx(math.pi * math.sqrt(100 / ms) * iso.natural_hz)
    assert round(fs) == 157 and round(fs / iso.natural_hz) == 22

    def bar(freq: float) -> float:
        beta = 2 * math.pi * freq * math.sqrt(ms / k)
        return 1 / abs(math.cos(beta) - (100 / ms) * beta * math.sin(beta))

    def massless(freq: float) -> float:
        return 1 / abs(1 - (freq / iso.natural_hz) ** 2)

    assert bar(1e-3) == pytest.approx(massless(1e-3))  # the small-β limit
    assert round(100 * bar(25), 1) == quoted("isolation", "8.9 %")
    assert round(100 * massless(25), 1) == quoted("isolation", "8.6 %")
    assert round(100 * bar(100), 2) == quoted("isolation", "1.09 %")
    assert round(100 * massless(100), 2) == quoted("isolation", "0.50 %")
