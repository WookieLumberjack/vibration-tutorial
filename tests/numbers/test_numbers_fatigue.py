"""The numbers `theory/fatigue.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math
from dataclasses import replace

import pytest
from notes_quoting import quoted


def test_fatigue_worked_example():
    """The Theory's worked example: the default stress on the default welded detail, the narrow-band damage
    rate from its rounded figures, Dirlik's and the record's lives; a notch and a mean stress; the Eurocode
    knee and cut-off; the FDS's time compression."""
    from vib_tutorial.core.fatigue import Curve, narrow_band_rate
    from vib_tutorial.course import fatigue_figures
    from vib_tutorial.course.fatigue_trials import OPENING
    from vib_tutorial.view_models import fatigue as view
    from vib_tutorial.view_models.live_fatigue import spectral

    s, c = OPENING, Curve()
    assert (s.arm, s.payload, s.k_arm, s.k_mount) == (2.0, 1.0, 400.0, 40.0) and view.BAND == (10.0, 250.0)
    assert s.zeta == pytest.approx(quoted("fatigue", "2 %")) and s.level == quoted("fatigue", "0.02")
    assert view.bracket(s).stress_per_newton == quoted("fatigue", "0.25")
    assert view.curve(s) == c and c.K / 1e12 == pytest.approx(quoted("fatigue", "1.024"))
    run = view.live(s)
    assert view.modes(run) == pytest.approx((quoted("fatigue", "30.1"), quoted("fatigue", "75.4")), abs=0.05)
    p = spectral(view.bracket(s), view.shaking(s), c)
    r = p.rates
    assert r.sigma == pytest.approx(quoted("fatigue", "30.4"), abs=0.05)
    assert (r.nu0, r.nup) == pytest.approx((quoted("fatigue", "62.9"), quoted("fatigue", "77.8")), abs=0.05)
    assert r.alpha2 == pytest.approx(quoted("fatigue", "0.81"), abs=0.005)
    assert (2 * math.sqrt(2) * 30.4) ** 3 == pytest.approx(636_000, rel=0.001)
    assert math.gamma(2.5) == pytest.approx(1.329, abs=0.0005)
    nb = p.narrow_band
    assert nb * 1e5 == pytest.approx(quoted("fatigue", "5.18"), abs=0.005)
    assert 62.9 * 636_000 * 1.329 / 1.024e12 * 1e5 == pytest.approx(quoted("fatigue", "5.19"), abs=0.005)
    assert 1 / nb == pytest.approx(19_300, abs=50)
    assert 1 / nb / 3600 == pytest.approx(quoted("fatigue", "5.36"), abs=0.005)
    assert p.dirlik * 1e5 == pytest.approx(quoted("fatigue", "4.62"), abs=0.005)
    assert 1 / p.dirlik / 3600 == pytest.approx(quoted("fatigue", "6.01"), abs=0.005)
    assert 100 * (nb / p.dirlik - 1) == pytest.approx(quoted("fatigue", "12 %"), abs=0.5)
    # a minute's run, seeded: the readout as it prints
    for _ in range(60):
        run.advance(1.0)
    assert view.sig(run.cycles()) == "4620"  # as the readout prints it
    assert view.sig(run.damage()) == "0.00307" and run.damage() == pytest.approx(quoted("fatigue", "0.00307"), abs=5e-6)
    assert 1 / run.damage_rate() / 3600 == pytest.approx(quoted("fatigue", "5.43"), abs=0.005)
    assert 100 * (1 - p.dirlik / run.damage_rate()) == pytest.approx(quoted("fatigue", "10 %"), abs=0.5)
    assert "a life of 5.43 hours" in view.readout(run)
    # a notch, and a mean stress
    kf = 1 + quoted("fatigue", "0.8") * (2.5 - 1)
    assert kf == pytest.approx(quoted("fatigue", "2.2")) and kf**3 == pytest.approx(quoted("fatigue", "10.6"), abs=0.05)
    assert 1 / p.dirlik / kf**3 / 60 == pytest.approx(34, abs=0.5)  # minutes, from 6.01 hours
    assert 100 / (1 - 200 / 600) == pytest.approx(150)
    assert 100 / (1 - (200 / 600) ** 2) == pytest.approx(quoted("fatigue", "112.5"))
    assert (fatigue_figures.S_AR, fatigue_figures.S_U, fatigue_figures.EXAMPLE) == (150.0, 600.0, (200.0, 100.0))
    # a range 10 % higher does 1.1^b times the damage
    higher = 1 + quoted("fatigue", "10 %") / 100
    assert higher == pytest.approx(quoted("fatigue", "1.1"))
    assert narrow_band_rate(replace(r, sigma=r.sigma * higher), c) / nb == pytest.approx(higher**c.b)
    # the Eurocode's knee and cut-off from its slopes
    assert (2 / 5) ** (1 / 3) == pytest.approx(0.737, abs=0.0005)
    assert (5 / 100) ** (1 / 5) == pytest.approx(0.549, abs=0.0005)
    # time compression with b = 8
    assert 10 ** (2 / 8) == pytest.approx(quoted("fatigue", "1.78"), abs=0.005)
    assert 10 * math.log10(10 ** (2 / 8)) == pytest.approx(quoted("fatigue", "2.5"))
