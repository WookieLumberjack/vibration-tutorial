"""The numbers `theory/pendulum.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_pendulum_trials():

    from vib_tutorial.core.pendulum import (
        Kind,
        Pendulum,
        conjugate_pivot,
        duffing_period,
        period,
        rod_period,
        swing,
    )

    p = Pendulum()
    assert (p.natural_hz, p.period0) == pytest.approx((0.498, 2.006), abs=5e-4)
    assert Pendulum(mass=7.0).period0 == pytest.approx(p.period0)
    assert period(p, math.radians(90)) == pytest.approx(2.368, abs=5e-4)
    assert 100 * (period(p, math.radians(30)) / p.period0 - 1) == pytest.approx(quoted("pendulum", "1.7 %"), abs=0.05)
    assert 100 * (period(p, math.radians(90)) / p.period0 - 1) == pytest.approx(quoted("pendulum", "18 %"), abs=0.5)
    # Duffing's estimate (either form) within 1 % up to about 75°
    for a, inside in ((70, True), (80, False)):
        T = period(p, math.radians(a))
        for guess in (duffing_period(p, math.radians(a)), p.period0 * (1 + math.radians(a) ** 2 / 16)):
            assert (100 * abs(guess / T - 1) < quoted("pendulum", "1 %")) == inside
    quarter = Pendulum(length=0.25)  # A quarter of the string
    assert (quarter.period0, period(quarter, math.radians(10))) == pytest.approx((1.003, 1.005), abs=5e-4)
    from vib_tutorial.view_models import pendulum as view
    from vib_tutorial.view_models.live_pendulum import COL, LivePendulum

    live = LivePendulum(Pendulum(zeta=0.003))  # Nearly over the top, dying away: its first whole swing
    live.hold(math.radians(175))
    live.let_go()
    live.advance(10.0)
    t, y = live.since_change()
    _, first, took = view.cycles(t, y[:, COL["theta"]])[0]
    assert math.degrees(first) == pytest.approx(150, abs=1.5) and took == pytest.approx(3.5, abs=0.05)
    assert took / p.period0 == pytest.approx(1.76, abs=0.005)
    rod = Pendulum(Kind.ROD)
    assert (rod.inertia, rod.equivalent_length, rod.period0) == pytest.approx((1 / 3, 0.667, 1.638), abs=5e-4)
    assert rod_period(1.0, 1 / math.sqrt(12)) == pytest.approx(1.524, abs=5e-4)
    assert conjugate_pivot(1.0, 0.5) == pytest.approx(0.167, abs=5e-4)
    assert rod_period(1.0, conjugate_pivot(1.0, 0.5)) == pytest.approx(rod.period0)
    disc = Pendulum(Kind.TORSION, length=0.1, spring=0.5)
    assert disc.natural_hz == pytest.approx(1.59, abs=0.005)
    assert period(disc, math.radians(170)) == pytest.approx(disc.period0, rel=1e-9)
    assert disc.period0 == pytest.approx(0.628, abs=5e-4)
    assert Pendulum(Kind.TORSION, length=0.2, spring=0.5).inertia == pytest.approx(4 * disc.inertia)  # twice r
    inv = Pendulum(Kind.INVERTED, spring=15.0)
    assert (inv.stiffness, inv.natural_hz) == pytest.approx((5.19, 0.363), abs=5e-4)
    assert 1 - period(inv, math.radians(60)) / inv.period0 == pytest.approx(0.10, abs=0.005)
    lean = Pendulum(Kind.INVERTED, spring=9.0, zeta=0.1)
    assert math.degrees(lean.leaning()) == pytest.approx(40.8, abs=0.05)
    _, th, _ = swing(lean, math.radians(1.0), 70.0)
    assert math.degrees(th[-1]) == pytest.approx(40.8, abs=0.1)


def test_pendulum_worked_example_and_inertia():
    """The figures Pendulums' worked example and its measured moment of inertia quote, on the page's defaults,
    and from the rounded figures they show."""

    from vib_tutorial.core.pendulum import Kind, Pendulum, duffing_period, period, swing

    p = Pendulum()
    assert (p.kind, p.mass, p.length, p.gravity, p.zeta) == (Kind.SIMPLE, 1.0, 1.0, quoted("pendulum", "9.81"), 0.0)
    assert (p.inertia, p.stiffness) == pytest.approx((1.0, 9.81))
    w0, f0, T0 = quoted("pendulum", "3.132"), quoted("pendulum", "0.4985"), quoted("pendulum", "2.006")
    assert p.omega0 == pytest.approx(w0, abs=5e-4) and p.natural_hz == pytest.approx(f0, abs=5e-5)
    assert p.period0 == pytest.approx(T0, abs=5e-4)
    assert w0 / (2 * math.pi) == pytest.approx(f0, abs=5e-5)  # from the rounded ω_n
    assert 2 * math.pi / w0 == pytest.approx(T0, abs=5e-4)
    a = math.radians(10)
    a_, moment, linear_moment, g = (
        quoted("pendulum", "0.1745"),
        quoted("pendulum", "1.703"),
        quoted("pendulum", "1.712"),
        quoted("pendulum", "9.81"),
    )
    assert a == pytest.approx(a_, abs=5e-5)
    assert float(p.moment(a)) == pytest.approx(moment, abs=5e-4)
    assert p.stiffness * a == pytest.approx(linear_moment, abs=5e-4)
    assert g * a_ == pytest.approx(linear_moment, abs=5e-4)
    assert 100 * (1 - moment / linear_moment) == pytest.approx(quoted("pendulum", "0.5 %"), abs=0.05)  # less
    grow = quoted("pendulum", "0.0019")
    assert a * a / 16 == pytest.approx(grow, abs=5e-5) and a_**2 / 16 == pytest.approx(grow, abs=5e-5)
    assert 100 * grow == pytest.approx(quoted("pendulum", "0.19 %"))
    assert 1 + grow == pytest.approx(quoted("pendulum", "1.0019"))
    exact = period(p, a)
    T = quoted("pendulum", "2.010")
    assert exact == pytest.approx(T, abs=5e-4) and T0 * 1.0019 == pytest.approx(T, abs=5e-4)
    longer = quoted("pendulum", "0.191 %")  # the readout's +0.191 %
    assert 100 * (exact / p.period0 - 1) == pytest.approx(longer, abs=0.0005)
    assert 100 * (duffing_period(p, a) / p.period0 - 1) == pytest.approx(longer, abs=0.0005)
    assert 8 * (exact - p.period0) == pytest.approx(
        quoted("pendulum", "0.03"), abs=0.005
    )  # behind after the eight swings drawn
    _, whole, linear = swing(p, a, 8 * p.period0, 4000)
    assert np.max(np.abs(whole - linear)) < 0.1 * a  # too little to see
    # Duffing's estimate keeps the period within 0.14 % up to 45°
    off = 100 * (1 - p.period0 * (1 + math.radians(45) ** 2 / 16) / period(p, math.radians(45)))
    assert off == pytest.approx(quoted("pendulum", "0.14 %"), abs=0.005)
    # From 90°, the string pulls three times the bob's weight at the bottom
    from vib_tutorial.view_models.live_pendulum import LivePendulum
    from vib_tutorial.view_models.pendulum import pull

    live = LivePendulum(p)
    live.hold(math.pi / 2)
    live.let_go()
    live.advance(period(p, math.pi / 2) / 4)
    assert pull(p, live.theta, live.omega)[2] == pytest.approx(3 * p.mass * p.gravity, rel=2e-3)
    # The series for large swings
    for deg in (30, 60, 90):
        A = math.radians(deg)
        series = 1 + A**2 / 16 + 11 * A**4 / 3072
        assert series == pytest.approx(period(p, A) / p.period0, rel=0.012)
    # Measuring J: the 1 m rod hung from its end
    rod = Pendulum(Kind.ROD)
    Tr, d, mdd = (
        quoted("pendulum", "1.638"),
        quoted("pendulum", "0.5"),
        quoted("pendulum", "0.25"),
    )  # its period, G's distance from the pivot, md²
    assert rod.period0 == pytest.approx(Tr, abs=5e-4) and d * d * rod.mass == mdd
    J = rod.mass * rod.gravity * d * rod.period0**2 / (4 * math.pi**2)
    assert J == pytest.approx(1 / 3) and J - mdd == pytest.approx(1 / 12)
    J_rounded, JG = 1 * 9.81 * d * Tr**2 / (4 * math.pi**2), quoted("pendulum", "0.0834")
    assert J_rounded == pytest.approx(quoted("pendulum", "0.3334"), abs=5e-5)
    assert quoted("pendulum", "0.3334") - mdd == pytest.approx(JG, abs=5e-5)
    assert J_rounded - mdd == pytest.approx(JG, abs=5e-5)
    assert 1 / 12 == pytest.approx(quoted("pendulum", "0.0833"), abs=5e-5)
    assert J / (J - 0.25) == pytest.approx(4.0)
    slow = 1 * 9.81 * 0.5 * ((1 + quoted("pendulum", "0.1 %") / 100) * rod.period0) ** 2 / (4 * math.pi**2)
    assert 100 * (slow / J - 1) == pytest.approx(quoted("pendulum", "0.2 %"), abs=5e-3)  # from 0.1 % slower
    assert 100 * ((slow - 0.25) / (1 / 12) - 1) == pytest.approx(quoted("pendulum", "0.8 %"), abs=0.05)
    # Kater: the two pivots are L_eq apart
    assert 0.4 + (1 / 12) / 0.4 == pytest.approx(Pendulum(Kind.ROD, pivot=0.4).equivalent_length)
