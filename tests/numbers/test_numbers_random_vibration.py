"""The numbers `theory/random_vibration.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_random_vibration_worked_example():
    """The Theory's worked example: the opening run (the Simulation page's chain on a base shaken 0.5–10 Hz), as the
    page shows it: its modes and input, Miles mode by mode from one common factor against the exact RMS (the Miles
    tab), Rice's rates and the largest peak over the Statistics tab's stretch, the analyzer's lines and how long the
    RMS takes; then the test profile's Grms from its segments, each from the figures it quotes too."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.random_vibration import Input, Quantity, rms_scatter, statistical_bandwidth
    from vib_tutorial.course import random_figures
    from vib_tutorial.course.random_trials import OPENING
    from vib_tutorial.view_models import random_vibration as v

    s = v.resolve(OPENING, ChainSystem.uniform(4))
    assert (s.kind, s.quantity, s.index) == (Input.BASE, Quantity.ACCELERATION, 3)
    assert (s.level, s.f_lo, s.f_hi) == (quoted("random_vibration", "0.01"), quoted("random_vibration", "0.5"), 10.0)
    assert s.f_hi - s.f_lo == quoted("random_vibration", "9.5")
    # the shaker example: 0.01 g²/Hz from 20 to 2000 Hz
    assert 0.01 * (2000 - 20) == pytest.approx(quoted("random_vibration", "19.8"))
    assert math.sqrt(19.8) == pytest.approx(quoted("random_vibration", "4.4"), abs=0.05)
    # a Gaussian's ±σ, ±2σ, ±3σ
    within = [100 * math.erf(n / math.sqrt(2)) for n in (1, 2, 3)]
    assert within[:2] == pytest.approx(
        [quoted("random_vibration", "68.3 %"), quoted("random_vibration", "95.4 %")], abs=0.05
    )
    assert within[2] == pytest.approx(quoted("random_vibration", "99.73 %"), abs=0.005)

    run = v.live(s)
    modes = run.result.modes
    assert [m.fn_hz for m in modes] == pytest.approx(
        [
            quoted("random_vibration", "1.11"),
            quoted("random_vibration", "3.18"),
            quoted("random_vibration", "4.88"),
            quoted("random_vibration", "5.98"),
        ],
        abs=0.005,
    )
    assert "Modes at 1.11, 3.18, 4.88, 5.98 Hz. The input: 0.308 g RMS" in v.info(run)
    assert run.input.rms == pytest.approx(quoted("random_vibration", "0.308"), abs=0.0005)
    f = np.linspace(1e-4, 40.0, 400_001)
    exact_input = math.sqrt(np.trapezoid(run.input.psd(f), f)) / 9.80665
    assert exact_input == pytest.approx(quoted("random_vibration", "0.309"), abs=0.0005)  # the edges' skirts
    for m in modes:
        assert m.zeta_modal == pytest.approx(m.omega_n / 400)
        assert m.fn_hz / (2 * m.zeta_modal) == pytest.approx(200 / (2 * math.pi))
    assert 200 / (2 * math.pi) == pytest.approx(quoted("random_vibration", "31.83"), abs=0.005)
    factors = [
        math.sqrt(math.pi / 2 * 31.83 * float(run.input.psd(np.array([m.fn_hz]))[0]) / 9.80665**2) for m in modes
    ]
    assert factors[:3] == pytest.approx([0.707] * 3, abs=0.0005)
    assert factors[3] == pytest.approx(quoted("random_vibration", "0.706"), abs=0.0005)
    shares = [abs(m.shape_mass_normalized.sum() * m.shape_mass_normalized[3]) for m in modes]
    assert shares == pytest.approx(
        [
            quoted("random_vibration", "1.241"),
            quoted("random_vibration", "0.333"),
            quoted("random_vibration", "0.120"),
            quoted("random_vibration", "0.0277"),
        ],
        abs=0.0005,
    )
    p = run.prediction
    quoted_miles = [
        quoted("random_vibration", "0.878"),
        quoted("random_vibration", "0.236"),
        quoted("random_vibration", "0.0847"),
        quoted("random_vibration", "0.0195"),
    ]
    assert [row[3] for row in p.miles] == pytest.approx(quoted_miles, rel=0.003)
    assert [row[5] for row in v.miles_view(run).rows] == ["0.878 g", "0.236 g", "0.0847 g", "0.0195 g"]
    assert math.sqrt(sum(x * x for x in quoted_miles)) == pytest.approx(quoted("random_vibration", "0.913"), abs=0.0005)
    assert p.miles_rms == pytest.approx(quoted("random_vibration", "0.913"), abs=0.0005)
    assert p.rms == pytest.approx(quoted("random_vibration", "0.907"), abs=0.0005)
    assert 100 * (p.miles_rms / p.rms - 1) == pytest.approx(quoted("random_vibration", "0.59 %"), abs=0.005)
    assert "(+0.59 %)" in v.miles_view(run).note
    R = run.rice
    assert (R.nu0, R.nu_peak, R.alpha, R.delta) == pytest.approx(
        (
            quoted("random_vibration", "1.40"),
            quoted("random_vibration", "2.47"),
            quoted("random_vibration", "0.567"),
            quoted("random_vibration", "0.43"),
        ),
        abs=0.005,
    )
    assert s.stretch == 60.0
    assert R.nu0 * 60 == pytest.approx(quoted("random_vibration", "84.1"), abs=0.05)
    assert R.peak_factor(60) == pytest.approx(quoted("random_vibration", "3.17"), abs=0.005)
    assert R.clumped_peak_factor(60) == pytest.approx(quoted("random_vibration", "3.05"), abs=0.005)
    assert R.peak_factor(60) * R.sigma == pytest.approx(quoted("random_vibration", "2.88"), abs=0.005)
    # the analyzer: 4 f_hi, blocks of 8192
    assert (run.fs, run.block) == (40.0, 8192)
    note = v.analyzer_note(run)
    assert "Lines Δf = 4.88 mHz apart, 7.9 across the narrowest peak" in note
    assert "A block is 205 s of the run, and one is added every 102 s" in note
    assert 1000 * run.fs / run.block == pytest.approx(quoted("random_vibration", "4.88"), abs=0.005)
    width = 2 * modes[0].zeta_modal * modes[0].fn_hz
    assert width == pytest.approx(quoted("random_vibration", "0.0384"), abs=0.00005)
    assert width * run.block / run.fs == pytest.approx(quoted("random_vibration", "7.9"), abs=0.05)
    # how long the RMS takes
    assert statistical_bandwidth(p) == pytest.approx(quoted("random_vibration", "0.138"), abs=0.0005)
    assert [100 * rms_scatter(p, t) for t in (60.0, 600.0, 3600.0)] == pytest.approx(
        [quoted("random_vibration", "17 %"), quoted("random_vibration", "5.5 %"), quoted("random_vibration", "2.2 %")],
        abs=0.5,
    )
    assert 100 * rms_scatter(p, 600.0) == pytest.approx(5.5, abs=0.05)
    assert 100 * rms_scatter(p, 3600.0) == pytest.approx(2.2, abs=0.05)
    # the page's figures: the computing section's grid
    from vib_tutorial.view_models.live_random import EDGES, KEEP, STEPS_A_PERIOD

    assert (STEPS_A_PERIOD, KEEP, EDGES) == (32, 8, 8)  # 32 a period, every 8th kept, 8 poles an edge
    assert run.input.step == pytest.approx(1 / (32 * s.f_hi))
    edge = float(run.input.psd(np.array([20.0]))[0] / run.input.psd(np.array([1.0]))[0])
    assert 10 * math.log10(edge) == pytest.approx(-48, abs=0.5)  # 48 dB down at f_s/2, an octave out

    # Davenport's general figures
    from vib_tutorial.core.random_vibration import davenport

    assert [davenport(c) for c in (100, 3000, 270_000)] == pytest.approx(
        [quoted("random_vibration", "3.2"), quoted("random_vibration", "4.1"), quoted("random_vibration", "5.1")],
        abs=0.05,
    )

    # the test profile: segment areas G1 f1/(p + 1) [(f2/f1)^(p+1) − 1]
    def area(f1, g1, f2, g2):
        p = math.log(g2 / g1) / math.log(f2 / f1)
        return g1 * f1 / (p + 1) * ((f2 / f1) ** (p + 1) - 1)

    prof = random_figures.PROFILE
    assert (prof[0][1], prof[1][1]) == (quoted("random_vibration", "0.01"), quoted("random_vibration", "0.04"))
    areas = [area(*prof[i], *prof[i + 1]) for i in range(3)]
    assert areas == pytest.approx([quoted("random_vibration", "1.5"), quoted("random_vibration", "16.8"), 15.0])
    assert sum(areas) == pytest.approx(quoted("random_vibration", "33.3"))
    assert math.sqrt(33.3) == pytest.approx(quoted("random_vibration", "5.77"), abs=0.005)
    assert 10 * math.log10(2) == pytest.approx(quoted("random_vibration", "3.01"), abs=0.005)
    f = np.geomspace(20, 2000, 200001)
    g = np.interp(np.log(f), np.log([q[0] for q in prof]), np.log([q[1] for q in prof]))
    assert np.trapezoid(np.exp(g), f) == pytest.approx(quoted("random_vibration", "33.3"), rel=1e-4)
