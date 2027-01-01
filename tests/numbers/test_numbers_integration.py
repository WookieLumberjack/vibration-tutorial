"""The numbers `theory/integration.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_integration_worked_example():
    """The Theory's worked example: the page's default (1 kg on 400 N/m from 10 mm, ten steps a period), each
    scheme's step from its closed form and as the readout prints it, the first points' Δt/T, and where each
    scheme's mass is after ten periods."""
    from vib_tutorial.core.integration import Load, Model, Scheme, exact, simulate, spectral
    from vib_tutorial.view_models import integration as v
    from vib_tutorial.view_models.integration import IntegrationTrial

    t = IntegrationTrial("", "")
    assert (t.mass, t.stiffness, t.damping, t.x0, t.per_period, t.force) == (1, 400, 0, 0.01, 10, 0)
    assert t.schemes == (Scheme.CENTRAL, Scheme.AVERAGE)
    live = v.live(t)
    central, average = v.scheme_rows(live)
    assert "ρ = 1, period 1.7 % short" in central.text and "3.2 % long" in average.text
    assert live.h / (2 * math.pi / 20) == pytest.approx(0.1)  # the first points land at a tenth
    model, load = Model(), Load()
    w = math.sqrt(400)
    assert w == 20 and w / (2 * math.pi) == pytest.approx(quoted("integration", "3.18"), abs=0.005)
    T = 2 * math.pi / w
    h = T / 10
    assert T == pytest.approx(quoted("integration", "0.314"), abs=0.0005)
    assert h == pytest.approx(quoted("integration", "0.0314"), abs=0.00005)
    O = w * h
    assert O == pytest.approx(quoted("integration", "0.628"), abs=0.0005)
    assert O / 2 == pytest.approx(quoted("integration", "0.314"), abs=0.0005)
    cd, aa = 2 * math.asin(O / 2), 2 * math.atan(O / 2)
    assert cd == pytest.approx(quoted("integration", "0.639"), abs=0.0005)
    assert 0.628 / 0.639 == pytest.approx(quoted("integration", "0.983"), abs=0.0005)
    assert aa == pytest.approx(quoted("integration", "0.609"), abs=0.0005)
    sp = {s: spectral(s, O) for s in (Scheme.CENTRAL, Scheme.AVERAGE, Scheme.LINEAR, Scheme.RK4)}
    assert O / cd - 1 == pytest.approx(sp[Scheme.CENTRAL].period_error)
    assert 100 * sp[Scheme.CENTRAL].period_error == pytest.approx(-1.7, abs=0.05)
    assert O / aa - 1 == pytest.approx(sp[Scheme.AVERAGE].period_error)
    assert 100 * sp[Scheme.AVERAGE].period_error == pytest.approx(3.2, abs=0.05)
    assert 100 * O**2 / 12 == pytest.approx(quoted("integration", "3.3 %"), abs=0.05)
    assert 100 * sp[Scheme.LINEAR].period_error == pytest.approx(1.6, abs=0.05)
    assert sp[Scheme.RK4].radius == pytest.approx(quoted("integration", "0.99959"), abs=0.000005)
    assert 100 * sp[Scheme.RK4].period_error == pytest.approx(0.11, abs=0.005)
    assert 100 * sp[Scheme.RK4].damping == pytest.approx(0.065, abs=0.0005)
    rk = sum((1j * O) ** k / math.factorial(k) for k in range(5))
    assert abs(rk) ** 2 == pytest.approx(1 - O**6 / 72 + O**8 / 576)
    assert 1 - 8**3 / 72 + 8**4 / 576 == pytest.approx(1.0)  # ρ = 1 at ωΔt = 2√2
    # ten periods: 100 steps of phase
    assert 100 * aa == pytest.approx(quoted("integration", "60.9"), abs=0.05)
    assert 20 * math.pi == pytest.approx(quoted("integration", "62.8"), abs=0.05)
    assert 20 * math.pi - 100 * aa == pytest.approx(quoted("integration", "1.95"), abs=0.005)
    assert 1.95 / (2 * math.pi) == pytest.approx(quoted("integration", "0.31"), abs=0.005)
    assert 10 * math.cos(1.95) == pytest.approx(-quoted("integration", "3.7"), abs=0.05)
    assert 100 * cd - 20 * math.pi == pytest.approx(quoted("integration", "1.08"), abs=0.005)
    assert 10 * math.cos(1.08) == pytest.approx(quoted("integration", "4.7"), abs=0.05)
    assert 20 * math.pi - 100 * float(np.angle(rk)) == pytest.approx(quoted("integration", "0.07"), abs=0.005)
    assert abs(rk) ** 100 == pytest.approx(quoted("integration", "0.960"), abs=0.0005)
    steps = 100
    times = np.arange(steps + 1) * h
    reference = exact(model, load, times)
    assert 1000 * reference[-1] == pytest.approx(10.0)  # the outline back at 10 mm
    for s in sp:
        x = simulate(s, model, load, h, steps, t.alpha)
        assert 1000 * x[-1] == pytest.approx(
            {
                Scheme.CENTRAL: quoted("integration", "4.7"),
                Scheme.AVERAGE: -quoted("integration", "3.7"),
                Scheme.LINEAR: 5.5,
                Scheme.RK4: quoted("integration", "9.6"),
            }[s],
            abs=0.05,
        )


def test_integration_trials():
    import math

    from vib_tutorial.core.integration import (
        Load,
        Model,
        Scheme,
        exact,
        simulate,
        spectral,
        stable_limit,
    )

    def at(per_period, scheme, alpha=-0.1):
        return spectral(scheme, 2 * math.pi / per_period, 0.0, alpha)

    assert Model().frequencies_hz()[0] == pytest.approx(quoted("integration", "3.18"), abs=0.005)
    assert at(10, Scheme.CENTRAL).period_error == pytest.approx(-quoted("integration", "1.7 %") / 100, abs=0.0005)
    assert at(10, Scheme.AVERAGE).period_error == pytest.approx(quoted("integration", "3.2 %") / 100, abs=0.0005)
    assert at(10, Scheme.LINEAR).period_error == pytest.approx(quoted("integration", "1.6 %") / 100, abs=0.0005)
    assert at(10, Scheme.RK4).period_error == pytest.approx(quoted("integration", "0.11 %") / 100, abs=0.00005)
    assert at(10, Scheme.RK4).damping == pytest.approx(quoted("integration", "0.065 %") / 100, abs=0.000005)
    assert 10 * at(10, Scheme.AVERAGE).period_error == pytest.approx(1 / 3, abs=0.02)
    assert 2 * math.pi / 3.0 == pytest.approx(2.09, abs=0.005) and at(3.0, Scheme.CENTRAL).radius > 1
    assert 2 * math.pi / 3.2 == pytest.approx(1.96, abs=0.005)
    assert at(3.2, Scheme.CENTRAL).radius == pytest.approx(1.0)
    assert at(3.2, Scheme.CENTRAL).period_error == pytest.approx(-0.29, abs=0.005)
    assert at(3.0, Scheme.AVERAGE).period_error == pytest.approx(0.30, abs=0.005)
    assert at(1.0, Scheme.AVERAGE).period_error + 1 == pytest.approx(2.5, abs=0.05)
    assert at(1.0, Scheme.AVERAGE).radius == pytest.approx(1.0)
    assert stable_limit(Scheme.LINEAR) == pytest.approx(2 * math.sqrt(3))
    assert 2 * math.sqrt(3) / (2 * math.pi) == (pytest.approx(0.55, abs=0.005))
    assert at(1.0, Scheme.LINEAR).radius > 1
    rk = at(5, Scheme.RK4)
    assert rk.period_error == pytest.approx(0.011, abs=0.0005) and 1 - rk.radius == pytest.approx(0.022, abs=0.0005)
    assert rk.damping == pytest.approx(0.018, abs=0.0005) and rk.radius**50 == pytest.approx(0.33, abs=0.005)
    assert at(5, Scheme.AVERAGE).period_error == pytest.approx(0.12, abs=0.005)
    eu = at(50, Scheme.EULER).radius
    assert eu - 1 == pytest.approx(0.008, abs=0.0005) and eu**50 - 1 == pytest.approx(0.48, abs=0.005)
    assert eu**500 == pytest.approx(50, abs=1)
    stiff = Model(stiff_hz=1000.0)
    f = stiff.frequencies_hz()
    assert f == pytest.approx([3.03, 1049], abs=0.5) and f[0] == pytest.approx(3.03, abs=0.005)
    h = 1 / f[0] / 50
    assert 2 * math.pi * f[1] * h == pytest.approx(43, abs=0.5) and 1 / (f[1] * h) == pytest.approx(1 / 7, abs=0.005)
    for scheme in (Scheme.CENTRAL, Scheme.RK4):
        x = simulate(scheme, stiff, Load(), h, 250)
        assert np.isnan(x[: int(0.020 / h) + 1]).any()
    assert np.all(np.isfinite(simulate(Scheme.AVERAGE, stiff, Load(), h, 250)))
    assert spectral(Scheme.HHT, 2 * math.pi * f[1] * h, 0.0, -0.3).radius == pytest.approx(0.57, abs=0.005)
    assert spectral(Scheme.HHT, 2 * math.pi * f[0] * h, 0.0, -0.3).damping == pytest.approx(0.00004, abs=0.000005)
    m, load = Model(), Load(0.0, 1.0, 2.0)
    h = 1 / m.frequencies_hz()[0] / 10
    t = np.arange(101) * h
    ref = exact(m, load, t)
    errs = {
        s: np.max(np.abs(simulate(s, m, load, h, 100) - ref)) / np.max(np.abs(ref))
        for s in (Scheme.FOH, Scheme.CENTRAL, Scheme.AVERAGE, Scheme.RK4)
    }
    assert errs[Scheme.FOH] == pytest.approx(0.013, abs=0.0005)
    assert [errs[s] for s in (Scheme.RK4, Scheme.CENTRAL, Scheme.AVERAGE)] == pytest.approx(
        [0.03, 0.41, 0.61], abs=0.005
    )


def test_integration_energy_and_choosing_the_step():
    """HHT-α's ρ∞ and its damping; the energy each scheme keeps over 10, 100 and 1000 periods of the page's
    oscillator at ten steps a period (its own steppers); and the steps a period each needs for a 1 % period
    error, with the explicit schemes' limits."""
    from scipy.optimize import brentq

    from vib_tutorial.core.integration import Load, Model, Run, Scheme, spectral, stable_limit

    alpha = -quoted("integration", "0.1")  # written −0.1
    assert (1 + alpha) / (1 - alpha) == pytest.approx(quoted("integration", "0.818"), abs=5e-4)
    assert (1 - 1 / 3) / (1 + 1 / 3) == pytest.approx(quoted("integration", "0.5"))
    for a in (alpha, -1 / 3):
        assert spectral(Scheme.HHT, 1e5, 0.0, a).radius == pytest.approx((1 + a) / (1 - a), abs=1e-3)
    assert round(100 * spectral(Scheme.HHT, 2 * math.pi / 10).damping, 2) == quoted("integration", "0.21 %")
    assert round(100 * spectral(Scheme.HHT, 2 * math.pi).damping, 1) == quoted("integration", "6.1 %")

    model, load = Model(), Load()
    w = math.sqrt(model.stiffness / model.mass)
    h = 2 * math.pi / w / 10
    start = 0.5 * model.stiffness * load.x0**2

    def energies(scheme: Scheme, steps: int) -> np.ndarray:
        run = Run(scheme, model, load.start(model), np.zeros(1), 0.0, load.at(model), -0.1)
        out = []
        for _ in range(steps):
            run.step(h)
            out.append((0.5 * model.mass * run.v[0] ** 2 + 0.5 * model.stiffness * run.x[0] ** 2) / start)
        return np.array(out)

    average = energies(Scheme.AVERAGE, 10_000)
    assert np.abs(average - 1).max() < 1e-9
    central = energies(Scheme.CENTRAL, 10_000)
    assert round(central.min(), 3) == quoted("integration", "0.901") == round(1 - (w * h) ** 2 / 4, 3)
    assert central[-100:].min() == pytest.approx(central[:100].min(), abs=2e-3)  # no drift
    rk4 = energies(Scheme.RK4, 10_000)
    assert (round(rk4[99], 3), round(rk4[999], 2), round(rk4[9999], 4)) == (
        quoted("integration", "0.922"),
        quoted("integration", "0.44"),
        quoted("integration", "0.0003"),
    )
    hht = energies(Scheme.HHT, 1000)
    assert (round(hht[99], 3), round(hht[999], 3)) == (quoted("integration", "0.774"), quoted("integration", "0.078"))

    def steps_for_one_percent(scheme: Scheme) -> float:
        target = quoted("integration", "1 %") / 100
        o = brentq(lambda o: abs(spectral(scheme, o).period_error) - target, 0.01, 1.5)
        return 2 * math.pi / o

    assert [round(steps_for_one_percent(s)) for s in (Scheme.CENTRAL, Scheme.AVERAGE, Scheme.HHT, Scheme.RK4)] == [
        13,
        18,
        20,
        5,
    ]
    assert round(stable_limit(Scheme.CENTRAL) / (2 * math.pi), 3) == quoted("integration", "0.318")
    assert round(stable_limit(Scheme.RK4) / (2 * math.pi), 3) == quoted("integration", "0.450")
    assert (quoted("integration", "0.8"), quoted("integration", "0.9")) == (0.8, 0.9)
