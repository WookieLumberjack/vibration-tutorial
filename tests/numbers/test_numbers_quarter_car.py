"""The numbers `theory/quarter_car.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_quarter_car_worked_example():
    """The Theory's worked example: the default car on a class C road at 72 km/h, the road's white velocity,
    the two modes' estimates, the body's damping, the travel's short answer against the full model, the
    readout's RMS values, and a 2.7 m wheelbase's nulls."""
    from vib_tutorial.core.quarter_car import CLASSES, Car, Output, Road, response
    from vib_tutorial.view_models.quarter_car import CarState

    t = CarState("", "")
    assert (t.grade, t.kmh, t.sprung, t.unsprung, t.spring, t.damper, t.tyre) == ("C", 72, 300, 40, 20, 1500, 200)
    car, road = Car(), Road("C", 20.0)
    assert CLASSES["C"] == pytest.approx(256e-6)
    gv = 4 * math.pi**2 * 256e-6 * 0.1**2 * 20
    assert gv * 1e3 == pytest.approx(quoted("quarter_car", "2.02"), abs=0.005)
    assert t.damper / 1e3 == quoted("quarter_car", "1.5")  # kN·s/m
    f = np.array([0.5, 3.0, 20.0])
    assert (2 * math.pi * f) ** 2 * road.psd(f) == pytest.approx(np.full(3, gv))  # white velocity
    ks = 20e3 * 200e3 / 220e3
    assert ks / 1e3 == pytest.approx(quoted("quarter_car", "18.2"), abs=0.05)
    bounce, hop = car.modes()
    assert math.sqrt(18_200 / 300) / (2 * math.pi) == pytest.approx(quoted("quarter_car", "1.24"), abs=0.005)
    assert bounce == pytest.approx(quoted("quarter_car", "1.24"), abs=0.01)
    assert math.sqrt(220_000 / 40) / (2 * math.pi) == pytest.approx(quoted("quarter_car", "11.8"), abs=0.05)
    assert hop == pytest.approx(quoted("quarter_car", "11.8"), abs=0.1)
    assert car.body_zeta() == pytest.approx(quoted("quarter_car", "0.31"), abs=0.005)
    assert math.sqrt(2.02e-3 * 300 / 6000) * 1e3 == pytest.approx(quoted("quarter_car", "10.1"), abs=0.06)
    assert math.sqrt(gv * 300 / 6000) * 1e3 == pytest.approx(quoted("quarter_car", "10.1"), abs=0.05)
    r = response(car, road)
    assert r.rms[Output.BODY] == pytest.approx(quoted("quarter_car", "1.48"), abs=0.005)
    assert r.rms[Output.TRAVEL] * 1e3 == pytest.approx(quoted("quarter_car", "10.7"), abs=0.05)
    assert 100 * r.load_ratio == pytest.approx(24, abs=0.5) and r.weight == pytest.approx(3334, abs=0.5)
    # the travel's short answer: exact for a rigid wheel, whatever the spring
    rigid = Car(unsprung=40.0, tyre=1e12)
    for spring in (10e3, 20e3, 40e3):
        stiff = Car(spring=spring, tyre=1e12)
        assert response(stiff, road).rms[Output.TRAVEL] == pytest.approx(math.sqrt(gv * 300 / 6000), rel=0.01)
    assert response(rigid, road).rms[Output.TRAVEL] < r.rms[Output.TRAVEL]
    # the best damper for comfort (ζ ≈ 0.2 on the body) and for grip (ζ ≈ 0.5)
    from vib_tutorial.core.quarter_car import best_damper

    dampers = np.geomspace(200, 10_000, 200)
    for output, zeta in ((Output.BODY, quoted("quarter_car", "0.2")), (Output.TYRE, quoted("quarter_car", "0.5"))):
        best = Car(damper=best_damper(car, road, output, dampers))
        assert best.body_zeta() == pytest.approx(zeta, abs=0.05)
    # wheelbase filtering
    tau = quoted("quarter_car", "2.7") / 20
    assert tau == pytest.approx(quoted("quarter_car", "0.135"))
    assert 1 / (2 * tau) == pytest.approx(quoted("quarter_car", "3.7"), abs=0.05)
    assert 1 / tau == pytest.approx(quoted("quarter_car", "7.4"), abs=0.05)


def test_quarter_car_trials():
    from dataclasses import replace

    from vib_tutorial.core.quarter_car import (
        Car,
        Output,
        Road,
        best_damper,
        response,
    )
    from vib_tutorial.view_models.live_car import LiveCar

    car, road = Car(), Road("C", 20.0)
    r = response(car, road)
    assert car.modes() == pytest.approx((quoted("quarter_car", "1.24"), quoted("quarter_car", "11.8")), abs=0.01)
    assert (r.rms[Output.BODY], r.load_ratio) == pytest.approx(
        (quoted("quarter_car", "1.48"), quoted("quarter_car", "24 %") / 100), abs=0.005
    )
    assert r.rms[Output.TRAVEL] == pytest.approx(0.0107, abs=5e-5)
    rough = response(car, Road("D", 30.0))
    assert (rough.rms[Output.BODY], rough.load_ratio, rough.lift_probability) == pytest.approx(
        (3.63, 0.59, 0.044), abs=0.005
    )
    dampers = np.geomspace(150.0, 10e3, 4000)
    assert best_damper(car, road, Output.BODY, dampers) == pytest.approx(830, abs=10)
    assert best_damper(car, road, Output.TYRE, dampers) == pytest.approx(2340, abs=10)
    soft = replace(car, damper=830.0)
    rs = response(soft, road)
    assert soft.body_zeta() == pytest.approx(0.17, abs=0.005)
    assert (rs.rms[Output.BODY], rs.load_ratio) == pytest.approx((1.36, 0.29), abs=0.005)
    assert rs.rms[Output.TRAVEL] == pytest.approx(0.0144, abs=5e-5)
    assert 1 - rs.rms[Output.BODY] / r.rms[Output.BODY] == pytest.approx(0.08, abs=0.005)
    firm = replace(car, damper=2340.0)
    rf = response(firm, road)
    assert (firm.body_zeta(), rf.load_ratio, rf.rms[Output.BODY]) == pytest.approx((0.48, 0.23, 1.72), abs=0.005)
    springy = replace(car, spring=10e3)
    rk = response(springy, road)
    assert (springy.modes()[0], rk.rms[Output.BODY]) == pytest.approx((0.90, 1.35), abs=0.005)
    assert 1 - rk.rms[Output.BODY] / r.rms[Output.BODY] == pytest.approx(0.09, abs=0.005)
    assert car.sprung * 9.80665 / springy.spring == pytest.approx(0.294, abs=5e-4)
    heavy = replace(car, unsprung=60.0)
    assert (heavy.modes()[1], response(heavy, road).load_ratio) == pytest.approx((9.6, 0.26), abs=0.05)
    run = LiveCar(car, road.speed, road.grade)
    for _ in range(300):
        run.advance(1.0)
    spectral = (r.rms[Output.BODY], r.rms[Output.TRAVEL], r.rms[Output.TYRE])
    assert run.rms() == pytest.approx(spectral, rel=0.05)  # the live drive's RMS: the PSDs' areas
