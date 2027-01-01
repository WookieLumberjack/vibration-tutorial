"""The numbers `theory/duffing.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_duffing_worked_example():
    """The Duffing & Mathieu page's worked example: the opening hardening spring and the parametric presets."""
    from vib_tutorial.core import duffing as d

    osc = d.PRESETS[0].osc
    assert (osc.mass, osc.stiffness, osc.damping, osc.cubic, osc.force) == (1.0, 400.0, 1.0, 1e5, 2.0)
    # small swings: f_n 3.18 Hz, ζ 0.025, 2m/c = 2 s
    assert osc.natural_hz == pytest.approx(quoted("duffing", "3.18"), abs=0.005)
    assert osc.zeta == pytest.approx(quoted("duffing", "0.025"))
    assert 100 * osc.zeta == pytest.approx(quoted("duffing", "2.5 %"))
    assert 2 * osc.mass / osc.damping == 2.0
    # the backbone at 50 mm: κ 587.5 N/m, 3.86 Hz
    assert osc.stiffness + quoted("duffing", "0.75") * osc.cubic * quoted("duffing", "0.05") ** 2 == pytest.approx(
        quoted("duffing", "587.5")
    )
    assert osc.kappa(0.05) == pytest.approx(quoted("duffing", "587.5"))
    assert float(osc.backbone_hz(0.05)) == pytest.approx(quoted("duffing", "3.86"), abs=0.005)
    # the peak: 71.5 mm on the backbone, κ 783.4, Ω 27.99 rad/s (4.45 Hz), F/cΩ = 71.5 mm, the cubic +96 %
    curve = d.response_curve(osc, 6.0)
    assert curve.tip == pytest.approx(quoted("duffing", "0.0715"), abs=0.00005)
    assert curve.tip * 1e3 == pytest.approx(quoted("duffing", "71.5"), abs=0.05)
    assert osc.kappa(0.0715) == pytest.approx(quoted("duffing", "783.4"), abs=0.05)
    assert osc.kappa(0.0715) - osc.stiffness == pytest.approx(quoted("duffing", "383.4"), abs=0.05)
    assert math.sqrt(783.4) == pytest.approx(quoted("duffing", "27.99"), abs=0.005)
    assert math.sqrt(783.4) / (2 * math.pi) == pytest.approx(quoted("duffing", "4.45"), abs=0.005)
    assert 2 / 27.99 == pytest.approx(quoted("duffing", "0.0715"), abs=0.00005)
    assert 100 * 383.4 / 400 == pytest.approx(quoted("duffing", "96 %"), abs=0.5)
    assert 100 * 0.75 * osc.cubic * curve.tip**2 / osc.stiffness == pytest.approx(
        quoted("duffing", "95.8 %"), abs=0.05
    )  # the readout
    assert osc.force / (osc.damping * 20.0) == pytest.approx(quoted("duffing", "0.1"))
    # the folds: 4.45 Hz (71.4 mm drops to 5.23 mm) and 3.64 Hz (24.0 mm jumps to 46.2 mm)
    hi, lo = sorted(curve.folds, key=lambda f: -f.freq_hz)
    assert (hi.freq_hz, hi.amplitude * 1e3, hi.lands_at * 1e3) == pytest.approx(
        (quoted("duffing", "4.45"), quoted("duffing", "71.4"), quoted("duffing", "5.23")), abs=0.005, rel=2e-3
    )
    assert hi.down and not lo.down
    assert lo.freq_hz == pytest.approx(quoted("duffing", "3.64"), abs=0.005)
    assert lo.amplitude * 1e3 == pytest.approx(quoted("duffing", "24.0"), abs=0.05)
    assert lo.lands_at * 1e3 == pytest.approx(quoted("duffing", "46.2"), abs=0.05)
    # inside the band at 4 Hz: 8.80, 52.0 (unstable), 58.3 mm; the upper checks to 1.99 N
    a, stable = d.amplitudes(osc, 4.0)
    assert a * 1e3 == pytest.approx(
        [quoted("duffing", "8.80"), quoted("duffing", "52.0"), quoted("duffing", "58.3")], abs=0.05
    )
    assert list(stable) == [True, False, True]
    # the simulated dots sit on the curve to about 1 %, on the upper branch too (κ 1.6 times k)
    for start in (a[0], a[2]):
        sim = d.DuffingSimulator(osc, d.Drive(freq_hz=4.0))
        sim.start_on(start)
        cycles = []
        while sim.t < 40.0 - 1e-9:
            cycles += sim.advance(min(5.0, 40.0 - sim.t)).cycles
        settled = np.mean([c.amplitude for c in cycles[-10:]])
        assert 100 * abs(settled / start - 1) < quoted("duffing", "1 %")
    w = 2 * math.pi * 4.0
    assert w == pytest.approx(quoted("duffing", "25.13"), abs=0.005)
    assert w * w == pytest.approx(quoted("duffing", "631.7"), abs=0.05)
    assert a[2] == pytest.approx(quoted("duffing", "0.0583"), abs=5e-5)
    assert osc.kappa(0.0583) == pytest.approx(quoted("duffing", "654.9"), abs=0.05)
    assert 654.9 - 631.7 == pytest.approx(quoted("duffing", "23.2"))
    assert 0.0583 * math.hypot(23.2, 25.13) == pytest.approx(quoted("duffing", "1.99"), abs=0.005)
    # the pump: μ 0.3 at 6.37 Hz, threshold 4ζ = 0.1, growth 1.0 /s against Floquet's 0.0498 ω_n = 0.996 /s
    lin = next(p.osc for p in d.PRESETS if p.name == "Parametric resonance")
    hard = next(p for p in d.PRESETS if p.name == "Parametric resonance, hardening")
    assert lin.pump == quoted("duffing", "0.3") and hard.osc.pump == 0.3
    assert hard.freq_hz == pytest.approx(quoted("duffing", "6.37"), abs=0.005)
    assert 4 * lin.zeta == pytest.approx(quoted("duffing", "0.1"))
    assert (0.3 / 4 - 0.025) * 20 == pytest.approx(quoted("duffing", "1.0"))
    growth = float(d.floquet_growth(lin.zeta, np.array([2.0]), np.array([0.3]))[0, 0])
    assert growth == pytest.approx(quoted("duffing", "0.0498"), abs=0.00005)
    assert 0.0498 * 20 == pytest.approx(quoted("duffing", "0.996"))
    # the tongue: undamped 5.87 to 6.83 Hz, the page's 5.89 to 6.80
    assert (1 - lin.pump / 2, 1 + lin.pump / 2) == pytest.approx(
        (quoted("duffing", "0.85"), quoted("duffing", "1.15"))
    )  # 1 ± μ/2
    assert 6.37 * math.sqrt(0.85) == pytest.approx(quoted("duffing", "5.87"), abs=0.005)
    assert 6.37 * math.sqrt(1.15) == pytest.approx(quoted("duffing", "6.83"), abs=0.005)
    assert d.tongue_hz(lin) == pytest.approx((quoted("duffing", "5.89"), quoted("duffing", "6.80")), abs=0.005)
    # the hardening spring's settled swing: mΩ²/4 = 400, √(60² − 20²) = 56.6, κ 456.6, a = 27.5 mm
    w = 2 * math.pi * hard.freq_hz
    assert w * w / 4 == pytest.approx(400.0)
    assert math.sqrt(60.0**2 - 20.0**2) == pytest.approx(quoted("duffing", "56.6"), abs=0.05)
    assert 400 + 56.6 == pytest.approx(quoted("duffing", "456.6"))
    assert math.sqrt(56.6 / 75_000) * 1e3 == pytest.approx(quoted("duffing", "27.5"), abs=0.05)
    swing = d.parametric_amplitudes(hard.osc, hard.freq_hz)[0].max()
    assert swing * 1e3 == pytest.approx(quoted("duffing", "27.5"), abs=0.05)
    ueda = next(p.osc for p in d.PRESETS if p.name == "Chaos (Ueda)")
    assert (ueda.stiffness, ueda.damping, ueda.cubic, ueda.force) == (
        0.0,
        quoted("duffing", "0.05"),
        1.0,
        quoted("duffing", "7.5"),
    )


def test_duffing_live_numbers():
    """What the notes quote from the live page: the pluck's backbone, the upper branch's 1X and 3X, the response
    per newton at three levels, the landing rule, and the pump's landed growth rate."""
    from dataclasses import replace

    from scipy.optimize import brentq
    from test_duffing_view import TRIAL, run, started

    from vib_tutorial.view_models import live_duffing as ld

    # a pluck from 50 mm rings down the backbone
    t = TRIAL["Pluck it: the backbone"]
    live = started(t)
    live.advance(30.0)
    bone = ld.backbone(live)
    assert bone is not None
    osc = t.oscillator()
    assert 1e3 * bone.amplitude[0] == pytest.approx(quoted("duffing", "43.2"), abs=0.05)
    assert bone.freq_hz[0] == pytest.approx(quoted("duffing", "3.69"), abs=0.005)
    assert float(osc.backbone_hz(bone.amplitude[0])) == pytest.approx(quoted("duffing", "3.70"), abs=0.005)
    i = int(np.argmin(np.abs(1e3 * bone.amplitude - quoted("duffing", "10.4"))))
    assert 1e3 * bone.amplitude[i] == pytest.approx(10.4, abs=0.05)
    assert bone.freq_hz[i] == pytest.approx(quoted("duffing", "3.21"), abs=0.005)

    # the upper branch at 4 Hz: 1X and 3X, landed by the rule the notes give
    assert ld.TOLERANCE == quoted("duffing", "0.2 %") / 100 and ld.WINDOW == 3
    t = TRIAL["Two stable states"]
    live = started(t)
    landed, _ = run(live, 40.0)
    assert landed is not None and 1e3 * landed.amplitude == pytest.approx(quoted("duffing", "57.8"), abs=0.05)
    h = ld.harmonics(live)
    assert h is not None
    assert 1e3 * h.amplitudes[h.orders.index(3.0)] == pytest.approx(quoted("duffing", "1.01"), abs=0.005)

    # homogeneity: the peak per newton at 0.5 N and 2 N, against the linear spring's 50 mm/N
    base = TRIAL["Hardening spring: up, then down"]
    for force, per_newton, at_hz in (
        (quoted("duffing", "0.5"), quoted("duffing", "47.5"), quoted("duffing", "3.35")),
        (2.0, quoted("duffing", "35.7"), quoted("duffing", "4.45")),
    ):
        o = replace(base, force=force).oscillator()
        a = brentq(lambda a, o=o: a * o.damping * 2 * math.pi * float(o.backbone_hz(a)) - o.force, 1e-6, 1.0)
        assert 1e3 * a / force == pytest.approx(per_newton, abs=0.05)
        assert float(o.backbone_hz(a)) == pytest.approx(at_hz, abs=0.005)
    assert 1e3 / (base.damping * 2 * math.pi * base.oscillator().natural_hz) == pytest.approx(50.0)

    # the pumped hardening spring: its landed growth rate and settled swing
    t = TRIAL["Pump a hardening spring"]
    live = started(t)
    landed, pumped = run(live, 40.0)
    assert pumped is not None and pumped.grows
    assert pumped.rate == pytest.approx(quoted("duffing", "0.0497"), abs=0.00005)
    assert landed is not None and 1e3 * landed.amplitude == pytest.approx(quoted("duffing", "27.4"), abs=0.05)


def test_duffing_perturbation_methods():
    """Perturbation methods: Lindstedt–Poincaré's backbone to first and second order, harmonic balance's and the
    exact free swing's (its period by quadrature, its 3X by a Fourier sum over one period), at 20 and 50 mm."""
    from scipy.integrate import quad, solve_ivp

    from vib_tutorial.core import duffing as d

    osc = d.PRESETS[0].osc
    m, k, k3 = osc.mass, osc.stiffness, osc.cubic
    fn = osc.natural_hz

    def exact(a: float) -> tuple[float, float]:
        """The free swing of largest displacement a: its frequency, Hz, and its 3X, m."""

        def v(x: float) -> float:
            return 0.5 * k * x * x + 0.25 * k3 * x**4

        period = 4 * quad(lambda u: a * math.cos(u) / math.sqrt(2 / m * (v(a) - v(a * math.sin(u)))), 0, math.pi / 2)[0]
        swing = solve_ivp(
            lambda t, y: [y[1], -(k * y[0] + k3 * y[0] ** 3) / m],
            [0, period],
            [a, 0],
            rtol=1e-11,
            atol=1e-14,
            dense_output=True,
        )
        t = np.linspace(0, period, 4001)[:-1]
        return 1 / period, float(2 * np.mean(swing.sol(t)[0] * np.cos(6 * np.pi * t / period)))

    assert k3 * 0.02**2 / k == pytest.approx(quoted("duffing", "0.1"))
    assert k3 * 0.05**2 / k == pytest.approx(quoted("duffing", "0.625"))
    for a in (0.02, 0.05):
        e = k3 * a * a / k
        first, second = fn * (1 + 3 / 8 * e), fn * (1 + 3 / 8 * e - 21 / 256 * e * e)
        balance = float(osc.backbone_hz(a))
        f, three = exact(a)
        if a == 0.02:
            assert round(f, 2) == round(first, 2) == round(second, 2) == round(balance, 2) == quoted("duffing", "3.30")
            assert max(abs(x / f - 1) for x in (first, second, balance)) < quoted("duffing", "0.1 %") / 100
        else:
            assert (round(first, 2), round(second, 2), round(f, 2)) == (
                quoted("duffing", "3.93"),
                quoted("duffing", "3.83"),
                quoted("duffing", "3.85"),
            )
            assert round(balance, 2) == 3.86 and abs(balance - f) < min(abs(first - f), abs(second - f))
            assert round(1e3 * k3 * a**3 / (32 * k), 2) == quoted("duffing", "0.98")
            assert round(1e3 * three, 2) == quoted("duffing", "0.67")
