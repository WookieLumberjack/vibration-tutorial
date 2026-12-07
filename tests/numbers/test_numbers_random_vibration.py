"""The numbers `theory/random_vibration.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_random_vibration_worked_example():
    """The Theory's worked example: the default base shake on the default chain, Miles mode by mode from one
    common factor, the exact RMS, Rice's rates and the largest peak over the Statistics tab's stretch; then the
    test profile's Grms from its segments, each from the figures it quotes too."""
    from vib_tutorial.core.modal import modal_analysis
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.random_vibration import Input, Output, Quantity, RandomInput, predict, rice
    from vib_tutorial.course import random_figures
    from vib_tutorial.course.random_trials import OPENING
    from vib_tutorial.view_models.random_vibration import resolve

    t = resolve(OPENING, ChainSystem.uniform(4))
    assert (t.kind, t.f_hi, t.quantity, t.index) == (Input.BASE, 10.0, Quantity.ACCELERATION, 3)
    assert t.level == quoted("random_vibration", "0.01")
    # the shaker example: 0.01 g²/Hz from 20 to 2000 Hz
    assert 0.01 * (2000 - 20) == pytest.approx(quoted("random_vibration", "19.8"))
    assert math.sqrt(19.8) == pytest.approx(quoted("random_vibration", "4.4"), abs=0.05)
    # the record: 2.5 samples a period of the band's top
    from vib_tutorial.core.random_vibration import sample_rate

    assert sample_rate(RandomInput()) / RandomInput().f_hi == pytest.approx(quoted("random_vibration", "2.5"))
    # a Gaussian's ±σ, ±2σ, ±3σ
    within = [100 * math.erf(n / math.sqrt(2)) for n in (1, 2, 3)]
    assert within[:2] == pytest.approx(
        [quoted("random_vibration", "68.3 %"), quoted("random_vibration", "95.4 %")], abs=0.05
    )
    assert within[2] == pytest.approx(quoted("random_vibration", "99.73 %"), abs=0.005)
    # one block's PSD estimate scatters by 100 %: |X|² of white noise is exponential, its σ its mean
    x = np.random.default_rng(1).standard_normal(1 << 16)
    power = np.abs(np.fft.rfft(x)[1:-1]) ** 2
    assert 100 * power.std() / power.mean() == pytest.approx(quoted("random_vibration", "100 %"), rel=0.03)
    s = ChainSystem.uniform(4)
    inp = RandomInput()
    assert inp.rms == pytest.approx(quoted("random_vibration", "0.316"), abs=0.0005)
    r = modal_analysis(s)
    for m in r.modes:
        assert m.zeta_modal == pytest.approx(m.omega_n / 400)
        assert m.fn_hz / (2 * m.zeta_modal) == pytest.approx(200 / (2 * math.pi))
    assert 200 / (2 * math.pi) == pytest.approx(quoted("random_vibration", "31.83"), abs=0.005)
    factor = math.sqrt(math.pi / 2 * 31.83 * 0.01)
    assert factor == pytest.approx(0.707, abs=0.0005)
    shares = [abs(m.shape_mass_normalized.sum() * m.shape_mass_normalized[3]) for m in r.modes]
    assert shares == pytest.approx(
        [
            quoted("random_vibration", "1.241"),
            quoted("random_vibration", "0.333"),
            quoted("random_vibration", "0.120"),
            quoted("random_vibration", "0.028"),
        ],
        abs=0.0005,
    )
    p = predict(s, inp, Output(Quantity.ACCELERATION, 3), r)
    miles = [row[3] for row in p.miles]
    assert miles == pytest.approx(
        [
            quoted("random_vibration", "0.878"),
            quoted("random_vibration", "0.236"),
            quoted("random_vibration", "0.085"),
            quoted("random_vibration", "0.020"),
        ],
        abs=0.0005,
    )
    assert [0.707 * x for x in (1.241, 0.333, 0.120, 0.028)] == pytest.approx(
        [
            quoted("random_vibration", "0.878"),
            quoted("random_vibration", "0.236"),
            quoted("random_vibration", "0.085"),
            quoted("random_vibration", "0.020"),
        ],
        abs=0.001,
    )
    assert math.sqrt(0.878**2 + 0.236**2 + 0.085**2 + 0.020**2) == pytest.approx(
        quoted("random_vibration", "0.913"), abs=0.0005
    )
    assert p.miles_rms == pytest.approx(quoted("random_vibration", "0.913"), abs=0.0005)
    assert p.rms == pytest.approx(quoted("random_vibration", "0.911"), abs=0.0005)
    assert 100 * (p.miles_rms / p.rms - 1) == pytest.approx(quoted("random_vibration", "0.2 %"), abs=0.05)
    R = rice(p)
    assert (R.nu0, R.nu_peak, R.alpha, R.delta) == pytest.approx(
        (
            quoted("random_vibration", "1.40"),
            quoted("random_vibration", "2.47"),
            quoted("random_vibration", "0.565"),
            quoted("random_vibration", "0.43"),
        ),
        abs=0.005,
    )
    assert R.nu0 * 60 == pytest.approx(quoted("random_vibration", "83.8"), abs=0.05)
    assert R.peak_factor(60) == pytest.approx(quoted("random_vibration", "3.17"), abs=0.005)
    assert R.clumped_peak_factor(60) == pytest.approx(quoted("random_vibration", "3.05"), abs=0.005)
    assert R.peak_factor(60) * R.sigma == pytest.approx(quoted("random_vibration", "2.89"), abs=0.005)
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
