"""The numbers `theory/bearings.html` (the Bearings page's notes) quote, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call). The sections
moved from the old rotor page keep some ties where their models are tested (`test_fluid_bearing.py`,
`test_rotor_film.py`, `test_rotor_magnet.py`, `test_numbers_rotor.py`'s other bearings)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core.fluid_bearing import rigid_threshold
from vib_tutorial.core.rotor_simulator import RPM
from vib_tutorial.core.rotor_stability import stability_onset
from vib_tutorial.course.bearings_trials import MAGNETIC, BearingsTrial
from vib_tutorial.view_models import bearings as view

GRAVITY = 9.81


def film():
    f = view.film_at(BearingsTrial().system())
    assert f is not None, "the journal-bearing rotor"
    return f


def test_the_film_holds_the_journal():
    f = film()
    assert round(f.load, 1) == quoted("bearings", "5.9") and round(f.load / GRAVITY, 1) == quoted("bearings", "0.6")
    eps = [round(f.on_rotor(rpm / RPM).eccentricity, 3) for rpm in (100, 1000, 3000)]
    assert eps == [quoted("bearings", "0.815"), quoted("bearings", "0.478"), quoted("bearings", "0.248")]
    st = f.on_rotor(3000 / RPM)
    assert round(f.clearance * (1 - st.eccentricity) * 1e6, 1) == quoted("bearings", "11.3")
    assert round(st.k[0, 1] / 1e6, 2) == quoted("bearings", "1.35")
    assert round(st.k[1, 0] / 1e6, 2) == -quoted("bearings", "1.96")


def test_a_rigid_rotors_threshold_on_the_pages_bearing():
    f = film()
    rows = []
    for rpm in (1000, 5000):
        s = f.state(rpm / RPM)
        k_eq, w2 = rigid_threshold(s.k, s.c)
        rows.append((round(s.eccentricity, 3), round(math.sqrt(w2) / s.omega, 2), k_eq / w2))
    assert rows[0][:2] == (0.478, quoted("bearings", "0.52")) and round(rows[0][2]) == 230
    assert rows[1][:2] == (quoted("bearings", "0.162"), quoted("bearings", "0.51"))
    assert round(rows[1][2], 1) == quoted("bearings", "10.5")
    omega = f.threshold(80_000 / RPM)
    assert omega is not None and round(omega * RPM) == 21_316
    t = f.state(omega)
    assert round(math.sqrt(rigid_threshold(t.k, t.c)[1]) / omega, 2) == quoted("bearings", "0.50")


def test_a_shorter_looser_bearing_whips_later():
    loaded = BearingsTrial(bearing_length=quoted("bearings", "2.5") * 1e-3, clearance=30e-6).system()
    onset = stability_onset(loaded, 10_000 / RPM)
    assert onset is not None and round(onset.omega * RPM) == 7134
    f = view.film_at(loaded)
    assert f is not None and round(f.on_rotor(4000 / RPM).eccentricity, 2) == quoted("bearings", "0.79")


def test_the_magnetic_bearing():
    s = BearingsTrial(preset=MAGNETIC).system()
    m = s.bearing_a.magnet
    assert m is not None
    assert m.kp / 1e3 == quoted("bearings", "3.5")  # A/mm
    assert round(abs(s.bearing_loads[0]) / m.current_gain, 2) == quoted("bearings", "0.29")
    k, c = m.equivalent(100.0)
    assert (round(float(k) / 1e3, 1), round(float(c), 1)) == (quoted("bearings", "58.8"), quoted("bearings", "85.9"))


def test_the_squeeze_films_clearance():
    assert quoted("bearings", "0.2") == 0.2  # mm, the damper's (worked in test_numbers_rotor)


def test_worked_example_the_defaults():
    """The page opens on its first trial's rotor, heading for 1000 rpm: S, ε, χ and the eight coefficients."""
    from vib_tutorial.course.bearings_trials import TRIALS

    t = TRIALS[0]
    assert t.running_rpm() == 1000.0
    f = film()
    assert (f.viscosity, f.length, f.diameter) == (
        quoted("bearings", "0.03"),
        quoted("bearings", "0.005"),
        quoted("bearings", "0.01"),
    )
    n = 1000 / 60
    assert round(n, 1) == quoted("bearings", "16.7") and round(f.radius / f.clearance) == 333
    S = f.viscosity * n * f.length * f.diameter / f.load * (f.radius / f.clearance) ** 2
    assert S == pytest.approx(f.sommerfeld(1000 / RPM)) and round(S, 3) == quoted("bearings", "0.472")
    modified = S * (f.length / f.diameter) ** 2
    assert round(modified, 3) == quoted("bearings", "0.118")
    S_s = math.pi * modified
    assert round(S_s, 3) == quoted("bearings", "0.371")  # Ocvirk's
    st = f.on_rotor(1000 / RPM)
    eps = st.eccentricity
    assert round(eps, 3) == 0.478
    assert S_s * eps * math.sqrt(math.pi**2 * (1 - eps**2) + 16 * eps**2) == pytest.approx((1 - eps**2) ** 2)
    printed = 0.478
    tan_chi = math.pi * math.sqrt(1 - printed**2) / (4 * printed)  # from ε as the notes print it
    assert round(tan_chi, 2) == quoted("bearings", "1.44") and round(math.degrees(math.atan(tan_chi))) == 55
    assert round(math.degrees(st.attitude)) == 55 and round(100 * eps) == quoted("bearings", "48 %")
    assert round(15 * (1 - printed), 1) == quoted("bearings", "7.8")
    assert [float(f"{x:.3g}") for x in (st.k / 1e3).ravel()] == [877, 391, -1560, 1080]
    assert [float(f"{x:.3g}") for x in st.c.ravel()] == [12_300, -8500, -8500, 25_000]
    omega = 1000 / RPM
    assert round(omega, 1) == quoted("bearings", "104.7")
    assert round(st.c[0, 0] + st.c[1, 1]) == 37_216
    skew = st.k[0, 1] - st.k[1, 0]
    assert round(skew / 1e6, 2) == quoted("bearings", "1.95") == round(0.5 * omega * 37_216 / 1e6, 2)
    assert np.isclose(skew, 0.5 * omega * (st.c[0, 0] + st.c[1, 1]))
    onset = stability_onset(t.system(), 6000 / RPM)
    assert onset is not None and round(onset.omega * RPM) == 3576
