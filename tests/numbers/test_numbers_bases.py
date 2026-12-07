"""The numbers `theory/bases.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_bases_worked_example():
    """The figures Coordinates & bases' worked example quotes, on the page's defaults, and from the rounded figures
    they show."""

    from vib_tutorial.core.bases import TWO_PI, TwoMass, direction, rayleigh_hz
    from vib_tutorial.view_models.bases import BasesTrial, system

    s = system(BasesTrial("", ""))
    assert s == TwoMass(1.0, 1.0, 400.0, 100.0, 400.0, 0.0)
    M, _, K = s.matrices()
    assert K.tolist() == [[500.0, -100.0], [-100.0, 500.0]]
    hz, _ = s.modes()
    f1, f2 = quoted("bases", "3.183"), quoted("bases", "3.898")
    assert hz == pytest.approx([f1, f2], abs=5e-4)
    assert math.sqrt(400.0) / TWO_PI == pytest.approx(f1, abs=5e-4)
    beat = quoted("bases", "1.398")
    assert 1 / (f2 - f1) == pytest.approx(beat, abs=2e-3) and 1 / (hz[1] - hz[0]) == pytest.approx(beat, abs=5e-4)
    assert beat / 2 == pytest.approx(quoted("bases", "0.699"), abs=5e-4)
    assert rayleigh_hz(direction(0.0), M, K) == pytest.approx(quoted("bases", "3.559"), abs=5e-4)
    assert rayleigh_hz(direction(45.0), M, K) == pytest.approx(f1, abs=5e-4)
    _, U = TwoMass(m2=2.0).modes()
    apart = math.degrees(math.acos(abs(float(U[:, 0] @ U[:, 1]))))
    assert apart == pytest.approx(quoted("bases", "80.1"), abs=0.05)
    # One arrow: 11.8 % high along x₁; v = (1, 0.8), 38.7°, 6.3° off mode 1, only 0.3 % high.
    assert quoted("bases", "3.559") / f1 - 1 == pytest.approx(quoted("bases", "11.8 %") / 100, abs=5e-4)
    v = np.array([1.0, quoted("bases", "0.8")])
    kv, mv = float(v @ K @ v), float(v @ M @ v)
    assert (kv, mv) == pytest.approx((660.0, quoted("bases", "1.64")))  # 500 − 160 + 320, as the notes add it
    assert 500 - 2 * 100 * 0.8 + 500 * 0.8**2 == pytest.approx(kv)
    assert kv / mv == pytest.approx(quoted("bases", "402.4"), abs=0.05)
    assert math.sqrt(402.4) / TWO_PI == pytest.approx(quoted("bases", "3.193"), abs=5e-4)
    assert rayleigh_hz(v, M, K) == pytest.approx(3.193, abs=5e-4)
    assert math.degrees(math.atan(0.8)) == pytest.approx(quoted("bases", "38.7"), abs=0.05)
    assert 45 - 38.7 == pytest.approx(quoted("bases", "6.3"), abs=1e-9)
    assert 3.193 / 3.183 - 1 == pytest.approx(quoted("bases", "0.3 %") / 100, abs=5e-4)


def test_bases_trials():
    """The numbers Coordinates & bases' Things to try quote."""

    from vib_tutorial.core.bases import TwoMass, angle, direction, rayleigh_hz, transformed
    from vib_tutorial.course.bases_trials import TRIALS
    from vib_tutorial.view_models.bases import basis, system

    def note(name: str) -> str:
        return next(t for t in TRIALS if t.name.startswith(name)).note

    def says(name: str, *numbers: str) -> None:
        for n in numbers:
            assert n in note(name), (name, n)

    says("Pluck one mass", "0.699 s", "1.398 s")
    weak = TwoMass(k2=10.0).modes()[0]
    assert f"{weak[1]:.3f}" == "3.262" and f"{1 / (weak[1] - weak[0]):.1f}" == "12.7"
    t = next(t for t in TRIALS if t.name.startswith("The arrows along"))
    M, _, K = system(t).matrices()
    V = basis(t)
    assert transformed(V, M) == pytest.approx(np.eye(2), abs=1e-6)
    assert transformed(V, K) == pytest.approx(np.diag([400.0, 600.0]), abs=1e-4)
    says("The arrows along", "3.183 Hz", "3.898 Hz", "400 and 600 N/m")
    for name in ("Unequal masses", "A stiffer coupling"):
        s = system(next(t for t in TRIALS if t.name.startswith(name)))
        f, P = s.modes()
        says(name, f"{f[0]:.3f}", f"{f[1]:.3f}", f"{angle(P[:, 0]):.1f}°")
    _, P = TwoMass(m2=2.0).modes()
    says("Unequal masses", f"{angle(P[:, 1]):.1f}°", f"{math.degrees(math.acos(abs(float(P[:, 0] @ P[:, 1])))):.1f}°")
    t = next(t for t in TRIALS if t.name.startswith("Coupled through the masses"))
    M, _, K = system(t).matrices()
    V = basis(t)
    assert transformed(V, K) == pytest.approx(np.diag([400.0, 600.0]), abs=1e-4)
    assert transformed(V, M)[0, 1] == pytest.approx(-0.5, abs=1e-6)
    says("Coupled through the masses", "69.6°", "169.5°", "−0.5 kg")
    s = TwoMass()
    M, _, K = s.matrices()
    assert rayleigh_hz(direction(0.0), M, K) == pytest.approx(3.559, abs=5e-4)
    says("One arrow along x₁", "500 N/m", "3.559 Hz")
    says("One arrow along x₁", "11.8 %", "3.183 Hz", "0.3 % at 38.7°")
    assert rayleigh_hz(direction(38.7), M, K) / rayleigh_hz(direction(45.0), M, K) - 1 == pytest.approx(0.003, abs=5e-4)


def test_bases_mass_weighted():
    """The mass-weighted plane (the notes' *A plane in which they are at right angles*, and its trial): the scales,
    and the modes at right angles there whatever the masses."""
    from vib_tutorial.core.bases import TwoMass
    from vib_tutorial.course.bases_trials import TRIALS
    from vib_tutorial.view_models.bases import mode_angle, plane_view, system, weights

    s = TwoMass(m2=2.0)
    w = weights(s, True)
    assert w == pytest.approx((quoted("bases", "0.841"), quoted("bases", "1.189")), abs=5e-4)
    assert w[0] * w[1] == pytest.approx(1.0)
    assert mode_angle(s, False) == pytest.approx(quoted("bases", "80.1"), abs=0.05)
    for m2 in (0.2, 2.0, 10.0, 50.0):
        assert mode_angle(TwoMass(m2=m2), True) == pytest.approx(90.0, abs=1e-9)
    t = next(t for t in TRIALS if t.name == "Unequal masses, mass-weighted")
    assert t.weighted and system(t) == s
    assert mode_angle(TwoMass(m2=10.0), False) == pytest.approx(78.8, abs=0.05)  # the prediction's why
    p = plane_view(s, np.eye(2), False, True, True)
    a, b = (np.array([xs[1], ys[1]]) for xs, ys in p.modes)
    assert float(a @ b) == pytest.approx(0.0, abs=1e-9)  # drawn at right angles
    assert p.axes == ("√(m₁/m̄) x₁", "√(m₂/m̄) x₂")
