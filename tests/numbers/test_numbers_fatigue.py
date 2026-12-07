"""The numbers `theory/fatigue.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_fatigue_worked_example():
    """The Theory's worked example: the default stress on the default welded detail, the narrow-band damage
    rate from its rounded figures, Dirlik's and the record's lives; a notch and a mean stress; the Eurocode
    knee and cut-off; the FDS's time compression."""
    from vib_tutorial.core.fatigue import Curve, Stress, dirlik_damage, narrow_band_damage, rates, record
    from vib_tutorial.course import fatigue_figures
    from vib_tutorial.gui.fatigue import FatigueTrial

    t = FatigueTrial("", "")
    assert (t.stress, t.b, t.s_ref, t.n_ref, t.duration, t.seed) == (Stress(), 3.0, 80.0, 2e6, 600.0, 1)
    s, c = Stress(), Curve()
    assert (s.f1, s.sigma1, s.sigma2) == (2.0, 20.0, 0.0) and 100 * s.zeta1 == pytest.approx(quoted("fatigue", "2 %"))
    assert c.K / 1e12 == pytest.approx(quoted("fatigue", "1.024"))
    r = rates(s)
    assert (r.nu0, r.nup, r.alpha2) == pytest.approx(
        (quoted("fatigue", "1.99"), quoted("fatigue", "2.09"), quoted("fatigue", "0.95")), abs=0.005
    )
    assert (2 * math.sqrt(2) * 20) ** 3 == pytest.approx(181_000, rel=0.001)
    assert math.gamma(2.5) == pytest.approx(1.329, abs=0.0005)
    nb = narrow_band_damage(s, c)
    assert nb * 1e7 == pytest.approx(quoted("fatigue", "4.68"), abs=0.005)
    assert 1.99 * 181_000 * 1.329 / 1.024e12 * 1e7 == pytest.approx(quoted("fatigue", "4.68"), abs=0.01)
    assert 1 / nb / 1e6 == pytest.approx(quoted("fatigue", "2.13"), abs=0.005)
    assert 2.13e6 / 86400 == pytest.approx(quoted("fatigue", "24.7"), abs=0.05)
    assert 1 / nb / 86400 == pytest.approx(quoted("fatigue", "24.7"), abs=0.05)
    assert 1 / dirlik_damage(s, c) / 86400 == pytest.approx(quoted("fatigue", "25.1"), abs=0.05)
    rf = record(s, 600.0, 1).damage_rate(c)
    assert 1 / rf / 86400 == pytest.approx(quoted("fatigue", "25.1"), abs=0.05)
    assert 100 * (nb / rf - 1) == pytest.approx(quoted("fatigue", "1.4 %"), abs=0.05)
    # a notch, and a mean stress
    kf = 1 + quoted("fatigue", "0.8") * (2.5 - 1)
    assert kf == pytest.approx(quoted("fatigue", "2.2")) and kf**3 == pytest.approx(quoted("fatigue", "10.6"), abs=0.05)
    assert 1 / nb / 86400 / kf**3 == pytest.approx(quoted("fatigue", "2.3"), abs=0.05)
    assert 100 / (1 - 200 / 600) == pytest.approx(150)
    assert 100 / (1 - (200 / 600) ** 2) == pytest.approx(quoted("fatigue", "112.5"))
    assert (fatigue_figures.S_AR, fatigue_figures.S_U, fatigue_figures.EXAMPLE) == (150.0, 600.0, (200.0, 100.0))
    # a range 10 % higher does 1.1^b times the damage
    higher = 1 + quoted("fatigue", "10 %") / 100
    assert higher == pytest.approx(quoted("fatigue", "1.1"))
    assert narrow_band_damage(Stress(sigma1=20.0 * higher), c) / nb == pytest.approx(higher**c.b)
    # the Eurocode's knee and cut-off from its slopes
    assert (2 / 5) ** (1 / 3) == pytest.approx(0.737, abs=0.0005)
    assert (5 / 100) ** (1 / 5) == pytest.approx(0.549, abs=0.0005)
    # time compression with b = 8
    assert 10 ** (2 / 8) == pytest.approx(quoted("fatigue", "1.78"), abs=0.005)
    assert 10 * math.log10(10 ** (2 / 8)) == pytest.approx(quoted("fatigue", "2.5"))


def test_fatigue_trials():
    from vib_tutorial.core.fatigue import (
        Curve,
        Stress,
        dirlik_damage,
        life_text,
        narrow_band_damage,
        rates,
        record,
    )

    c, c5 = Curve(), Curve(b=5.0)
    one = Stress()
    r = record(one, 600.0)
    assert rates(one).alpha2 == pytest.approx(quoted("fatigue", "0.95"), abs=0.005)
    for est in (narrow_band_damage(one, c), dirlik_damage(one, c)):
        assert abs(est / r.damage_rate(c) - 1) < 0.015
    assert life_text(r.damage_rate(c)) == "25.1 days"
    two = Stress(sigma2=10.0)
    r2 = record(two, 600.0)
    assert rates(two).alpha2 == pytest.approx(0.46, abs=0.005) and rates(two).nu0 == pytest.approx(6.9, abs=0.05)
    assert narrow_band_damage(two, c) / r2.damage_rate(c) == pytest.approx(1.6, abs=0.05)
    assert dirlik_damage(two, c) / r2.damage_rate(c) == pytest.approx(0.92, abs=0.005)
    assert narrow_band_damage(two, c5) / r2.damage_rate(c5) == pytest.approx(1.6, abs=0.05)
    assert dirlik_damage(two, c5) / r2.damage_rate(c5) == pytest.approx(0.82, abs=0.005)
    average = np.mean([record(two, 600.0, k).damage_rate(c5) for k in range(1, 21)])
    assert dirlik_damage(two, c5) / average == pytest.approx(0.85, abs=0.005)
    assert life_text(record(Stress(sigma1=40.0), 600.0).damage_rate(c)) == "3.13 days"
    assert 1.1**3 == pytest.approx(1.33, abs=0.005)  # the damage rises by a third…
    assert 1 / 1.1**3 == pytest.approx(0.75, abs=0.005)  # …so a quarter of the life goes (#409 C-1)
    wide = Stress(zeta1=0.3)
    rw = record(wide, 600.0)
    assert rates(wide).alpha2 == pytest.approx(0.64, abs=0.005)
    assert narrow_band_damage(wide, c) / rw.damage_rate(c) == pytest.approx(1.15, abs=0.005)
    assert abs(dirlik_damage(wide, c) / rw.damage_rate(c) - 1) < 0.02
    short = [record(two, 20.0, k).damage_rate(c5) / r2.damage_rate(c5) for k in range(1, 11)]
    assert (min(short), max(short)) == pytest.approx((0.67, 1.53), abs=0.005)
