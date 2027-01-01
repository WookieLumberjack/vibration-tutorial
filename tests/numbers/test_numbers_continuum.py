"""The numbers `theory/continuum.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_continuum_worked_example():
    """The Theory's worked example: the guitar string (the page's default) on 12 elements, its speed and
    fundamental, modes 1 and 6 on each mesh, the 11 lumped modes under the cut-off, and its impedance."""
    from vib_tutorial.core.continuum import PRESETS, FEModel, Scheme, errors, flexible_hz

    p = PRESETS[0]
    c = p.continuum
    assert p.elements == 12 and c.tension == 73.0
    assert (c.length, 1e3 * c.line_density) == pytest.approx(
        (quoted("continuum", "0.648"), quoted("continuum", "6.40"))
    )
    assert math.sqrt(73 / 0.0064) == pytest.approx(106.8, abs=0.05) and c.speed == pytest.approx(106.8, abs=0.05)
    assert c.exact_hz(1)[0] == pytest.approx(quoted("continuum", "82.41"), abs=0.005)
    assert 106.8 / (2 * 0.648) == pytest.approx(quoted("continuum", "82.41"), abs=0.005)
    h = c.length / 12
    assert h == pytest.approx(quoted("continuum", "0.054"))
    assert math.pi / 12 == pytest.approx(quoted("continuum", "0.262"), abs=0.0005)
    assert (math.pi / 12) ** 2 / 24 == pytest.approx(quoted("continuum", "0.29 %") / 100, abs=0.00005)
    f = {s: flexible_hz(FEModel(c, 12, s)) for s in Scheme}
    err = {s: errors(FEModel(c, 12, s))[1] for s in Scheme}
    assert f[Scheme.LUMPED][0] == pytest.approx(quoted("continuum", "82.17"), abs=0.005)
    assert f[Scheme.CONSISTENT][0] == pytest.approx(quoted("continuum", "82.64"), abs=0.005)
    assert f[Scheme.MIXED][0] == pytest.approx(quoted("continuum", "82.41"), abs=0.005)
    assert 100 * abs(err[Scheme.MIXED][0]) == pytest.approx(quoted("continuum", "0.001 %"), abs=0.0005)
    assert 100 * err[Scheme.LUMPED][0] == pytest.approx(-0.29, abs=0.005)
    assert 100 * err[Scheme.CONSISTENT][0] == pytest.approx(0.29, abs=0.005)
    assert 6 * 82.407 == pytest.approx(494.4, abs=0.05)
    assert math.sin(math.pi / 4) / (math.pi / 4) == pytest.approx(0.900, abs=0.0005)
    assert 494.4 * 0.900 == pytest.approx(445, abs=0.5) and f[Scheme.LUMPED][5] == pytest.approx(445, abs=0.5)
    assert 100 * err[Scheme.LUMPED][5] == pytest.approx(-quoted("continuum", "10.0 %"), abs=0.05)
    assert 100 * err[Scheme.CONSISTENT][5] == pytest.approx(quoted("continuum", "10.3 %"), abs=0.05)
    assert 100 * err[Scheme.MIXED][5] == pytest.approx(-quoted("continuum", "1.4 %"), abs=0.05)
    assert f[Scheme.LUMPED].size == 11
    assert c.speed / (math.pi * h) == pytest.approx(quoted("continuum", "629.5"), abs=0.05)
    assert f[Scheme.LUMPED][10] == pytest.approx(quoted("continuum", "624.2"), abs=0.05)
    assert c.exact_hz(11)[10] == pytest.approx(quoted("continuum", "906.5"), abs=0.05)
    assert 100 * err[Scheme.LUMPED][10] == pytest.approx(-quoted("continuum", "31 %"), abs=0.5)
    assert math.sqrt(c.tension * c.line_density) == pytest.approx(quoted("continuum", "0.684"), abs=0.0005)
    # the page's readouts say the same: the Medium box's and the Mesh box's lines
    from vib_tutorial.core.continuum import string_dispersion
    from vib_tutorial.view_models import continuum as view

    state = view.ContinuumState("", "")
    assert "82.41 Hz" in view.info(state) and "0.684 N·s/m" in view.info(state)
    assert math.pi / h == pytest.approx(quoted("continuum", "58.2"), abs=0.05)
    assert "κ = π/Δx = 58.2 rad/m, 629.5 Hz" in view.mesh_text(state)
    # shaken at 200 Hz: the string's wave and the beads', which the lumped curve puts a little further on
    omega = 2 * math.pi * 200
    assert omega / c.speed == pytest.approx(quoted("continuum", "11.8"), abs=0.05)
    beads = 2 / h * math.asin(omega * h / (2 * c.speed))
    assert beads == pytest.approx(quoted("continuum", "12.0"), abs=0.05)
    assert float(string_dispersion(c, h, Scheme.LUMPED, beads)) == pytest.approx(omega)
    # at 700 Hz, past the cut-off: cosh(αΔx/2) = ωΔx/2c, and the endless chain's own ratio from mass to mass
    omega = 2 * math.pi * 700
    assert omega * h / (2 * c.speed) == pytest.approx(quoted("continuum", "1.112"), abs=0.0005)
    alpha_dx = 2 * math.acosh(omega * h / (2 * c.speed))
    assert alpha_dx == pytest.approx(quoted("continuum", "0.938"), abs=0.0005)
    k, m = c.tension / h, c.line_density * h
    b = 2 - m * omega**2 / k  # x_(j+1) + x_(j−1) = b x_j: its roots r and 1/r
    ratio = abs((b + math.sqrt(b * b - 4)) / 2)
    assert ratio == pytest.approx(math.exp(-alpha_dx)) and ratio == pytest.approx(
        quoted("continuum", "0.39"), abs=0.005
    )
    # two masses a cell, 3 to 1, the string's mass kept: the gap, and the upper branch's top at κ = 0
    from vib_tutorial.core import continuum_bodies as cb

    lo, hi = view.gap_hz(c, h, 3.0)
    assert (lo, hi) == pytest.approx((quoted("continuum", "363.5"), quoted("continuum", "629.5")), abs=0.05)
    m1, m2 = c.line_density * h / 2, 1.5 * c.line_density * h
    assert (m1 + m2, m2 / m1) == pytest.approx((2 * c.line_density * h, 3.0))
    assert hi == pytest.approx(c.speed / (math.pi * h))  # 2c/Δx: the even chain's cut-off
    top = float(cb.diatomic_dispersion(c, h, 3.0, np.array([0.0]))[0, 1]) / (2 * math.pi)
    assert top == pytest.approx(quoted("continuum", "726.9"), abs=0.05)
    assert top == pytest.approx(math.sqrt(2 * k * (1 / m1 + 1 / m2)) / (2 * math.pi))
    # the notes' general claims: the cut-off error and a cantilever's ratios
    assert 2 / math.pi - 1 == pytest.approx(-quoted("continuum", "36 %") / 100, abs=0.005)
    import scipy.optimize

    roots = [scipy.optimize.brentq(lambda b: math.cos(b) * math.cosh(b) + 1, a, a + 2) for a in (1.0, 4.0, 7.0)]
    shown = [quoted("continuum", "1.875"), quoted("continuum", "4.694"), quoted("continuum", "7.855")]
    assert roots == pytest.approx(shown, abs=0.0005)  # a cantilever's βL: cos βL cosh βL = −1
    # ten elements a wavelength, κh ≈ 0.63, keep a string's lumped error, (κh)²/24, under 2 %
    assert 2 * math.pi / 10 == pytest.approx(quoted("continuum", "0.63"), abs=0.005)
    assert 100 * (2 * math.pi / 10) ** 2 / 24 < quoted("continuum", "2 %")
    assert [(b / 1.87510) ** 2 for b in (4.69409, 7.85476)] == pytest.approx(
        [quoted("continuum", "6.27"), quoted("continuum", "17.5")], abs=0.05
    )  # roots to 5 figures; 17.55 to 3


def test_thick_beam_and_plate_worked_example():
    """The Theory's worked example, its second half (once Beams & plates'): the thick-beam trial's beam on mode 1,
    each theory's frequency, the first-order Timoshenko formula, the thickness-shear root and the wave speeds; then
    the trials' plate, from the figures it quotes too."""
    from vib_tutorial.core.beams_plates import (
        TWO_PI,
        Beam,
        Plate,
        Theory,
        beam_frequencies,
        beam_omega,
        rect_modes,
        wave_speeds,
    )
    from vib_tutorial.course.continuum_trials import DEEP_BEAM, STEEL

    assert (DEEP_BEAM["length"], DEEP_BEAM["depth"], DEEP_BEAM["width"]) == (1.0, 0.1, 0.05)
    assert (STEEL.E, STEEL.rho) == (210e9, 7850.0) and STEEL.nu == quoted("continuum", "0.3")
    assert DEEP_BEAM["length"] / DEEP_BEAM["depth"] == pytest.approx(10)  # L/h = 10
    b = Beam(1.0, 0.1, 0.05, STEEL)
    assert b.area == pytest.approx(quoted("continuum", "0.005"))
    assert b.inertia * 1e6 == pytest.approx(quoted("continuum", "4.167"), abs=5e-4)
    scale = math.sqrt(210e9 * b.inertia / (7850 * b.area))
    assert scale == pytest.approx(149.3, abs=0.05)
    assert math.pi**2 * 149.3 == pytest.approx(1474, abs=0.5)
    f = {th: float(beam_frequencies(b, 1, th)[0]) for th in Theory}
    assert f[Theory.EULER] == pytest.approx(quoted("continuum", "234.5"), abs=0.05)
    assert 1474 / TWO_PI == pytest.approx(quoted("continuum", "234.5"), abs=0.1)
    assert (math.pi * 0.1) ** 2 / 12 == pytest.approx(quoted("continuum", "0.00822"), abs=0.000005)
    assert f[Theory.RAYLEIGH] == pytest.approx(quoted("continuum", "233.6"), abs=0.05)
    G = STEEL.G
    assert G / 1e9 == pytest.approx(quoted("continuum", "80.8"), abs=0.05)
    assert 5 / 6 * G / 1e9 == pytest.approx(quoted("continuum", "67.3"), abs=0.05)
    assert 210 / 67.3 == pytest.approx(quoted("continuum", "3.12"), abs=0.005)
    assert f[Theory.SHEAR] == pytest.approx(quoted("continuum", "231.6"), abs=0.05)
    assert (math.pi * 0.1) ** 2 / 24 == pytest.approx(quoted("continuum", "0.00411"), abs=0.000005)
    assert 1 + 210 / 67.3 == pytest.approx(quoted("continuum", "4.12"), abs=0.005)  # 1 + E/κ_sG
    first = 1 - 0.00411 * 4.12
    assert first == pytest.approx(quoted("continuum", "0.9831"), abs=0.00005)
    assert first * 234.5 == pytest.approx(quoted("continuum", "230.5"), abs=0.05)
    assert 1 - (math.pi * 0.1) ** 2 / 24 * (1 + 210e9 / (5 / 6 * G)) == pytest.approx(
        f[Theory.TIMOSHENKO] / f[Theory.EULER], abs=1e-3
    )
    assert f[Theory.TIMOSHENKO] == pytest.approx(quoted("continuum", "230.7"), abs=0.05)
    assert 100 * (f[Theory.TIMOSHENKO] / f[Theory.EULER] - 1) == pytest.approx(
        -quoted("continuum", "1.64 %"), abs=0.005
    )
    assert 100 * (1 - f[Theory.TIMOSHENKO] / f[Theory.EULER]) < quoted("continuum", "2 %")  # mode 1 at L/h = 10
    assert float(beam_omega(b, math.pi, branch=1)) / TWO_PI / 1e3 == pytest.approx(
        quoted("continuum", "16.4"), abs=0.05
    )
    cut_off = math.sqrt(5 / 6 * G * b.area / (7850 * b.inertia)) / TWO_PI / 1e3
    assert cut_off == pytest.approx(quoted("continuum", "16.1"), abs=0.05)
    assert wave_speeds(b) == pytest.approx((5172, 2928), abs=0.5)
    # the bending wave's speed levels off at c_s, the thickness-shear branch's at c_b
    k = 1e4
    assert float(beam_omega(b, k)) / k == pytest.approx(2928, rel=1e-3)
    assert float(beam_omega(b, k, branch=1)) / k == pytest.approx(5172, rel=1e-3)

    p = Plate(0.6, 0.4, 0.003, STEEL)
    assert (p.a**2, p.b**2) == pytest.approx((quoted("continuum", "0.36"), quoted("continuum", "0.16")))
    assert p.a * p.b == pytest.approx(quoted("continuum", "0.24"))
    assert p.rigidity == pytest.approx(519, abs=0.5)
    assert p.surface_mass == pytest.approx(quoted("continuum", "23.55"), abs=0.005)
    assert p.scale == pytest.approx(quoted("continuum", "4.696"), abs=0.0005)
    assert math.pi**2 * (1 / 0.36 + 1 / 0.16) * 4.696 == pytest.approx(quoted("continuum", "418.4"), abs=0.05)
    assert rect_modes(p, 1)[0].freq_hz == pytest.approx(quoted("continuum", "66.6"), abs=0.05)
    assert 0.24 / 2 / 4.696 == pytest.approx(quoted("continuum", "0.026"), abs=0.0005)
    assert 0.24 / 2 / p.scale == pytest.approx(quoted("continuum", "0.026"), abs=0.0005)
    assert 1 / (0.24 / 2 / p.scale) == pytest.approx(39, abs=0.5)


def test_beams_plates_trials():
    import math

    from vib_tutorial.core.beams_plates import (
        Beam,
        Plate,
        Theory,
        beam_frequencies,
        beam_omega,
        circular_modes,
        rect_modes,
        wave_speeds,
    )

    b = Beam()
    e = beam_frequencies(b, 5, Theory.EULER)
    assert e[0] == pytest.approx(235, abs=0.5)
    ratio = {th: beam_frequencies(b, 5, th) / e for th in Theory}
    assert 1 / ratio[Theory.TIMOSHENKO][0] - 1 == pytest.approx(0.017, abs=5e-4)
    assert 1 / ratio[Theory.TIMOSHENKO][4] - 1 == pytest.approx(0.33, abs=0.005)
    assert ratio[Theory.TIMOSHENKO][4] == pytest.approx(0.75, abs=0.005)
    assert (ratio[Theory.SHEAR][4], ratio[Theory.RAYLEIGH][4]) == pytest.approx((0.78, 0.91), abs=0.005)
    slim = Beam(depth=0.02)
    r = beam_frequencies(slim, 10) / beam_frequencies(slim, 10, Theory.EULER)
    assert (1 - r[0], 1 - r[9]) == pytest.approx((0.0007, 0.060), abs=5e-4)
    assert wave_speeds(b)[1] == pytest.approx(2900, abs=50)
    cutoff = float(beam_omega(b, 1e-6, branch=1)) / (2 * math.pi)
    assert cutoff == pytest.approx(16e3, rel=0.02)
    assert float(beam_omega(b, math.pi, branch=1)) / (2 * math.pi) == pytest.approx(16.4e3, rel=0.01)
    plate = Plate()
    modes = rect_modes(plate, 6)
    assert [round(m.freq_hz, 1) for m in modes[:4]] == pytest.approx(
        [quoted("continuum", "66.6"), 128.1, 204.9, quoted("continuum", "230.5")], abs=0.1
    )
    assert (modes[5].m, modes[5].n) == (3, 2)
    square = rect_modes(Plate(0.4, 0.4), 6)
    assert (square[4].m, square[4].n, square[5].m, square[5].n) == (1, 3, 3, 1)
    assert square[4].freq_hz == pytest.approx(square[5].freq_hz)
    circle = circular_modes(Plate(0.2, 0.2, circular=True), 4)
    assert [m.root**2 for m in circle] == pytest.approx([10.22, 21.26, 34.88, 39.77], abs=0.005)
    assert [m.freq_hz for m in circle] == pytest.approx([191, 397, 652, 743], abs=0.5)
    per_hz = plate.area / (2 * plate.scale)
    assert (per_hz, 1 / per_hz) == pytest.approx((quoted("continuum", "0.026"), 39), rel=0.02)


def test_continuum_trials_numbers():
    """Continuous systems' Things to try: each number its notes quote, from the trial's own setup."""
    from scipy.optimize import brentq

    from vib_tutorial.core.beams_plates import Beam, beam_omega, rect_modes
    from vib_tutorial.core.continuum import FEModel, Scheme, errors
    from vib_tutorial.course.continuum_trials import TRIALS
    from vib_tutorial.view_models import continuum as v

    by = {t.name: t for t in TRIALS}

    def note(name: str, *numbers: str) -> None:
        for n in numbers:
            assert n in by[name].note, (name, n)

    beads = by["A string in beads"]
    string = v.medium(beads)
    assert 100 * errors(FEModel(string, 12, Scheme.LUMPED))[1][5] == pytest.approx(-10.0, abs=0.05)
    note("A string in beads", "10.0 %")
    shaken = by["Building the dispersion curve"]
    assert 2 * math.pi * shaken.freq_hz / v.medium(shaken).speed == pytest.approx(11.8, abs=0.05)
    note("Building the dispersion curve", "11.8 rad/m")
    assert v.mesh_top_hz(shaken) == pytest.approx(629.5, abs=0.05)
    assert shaken.predict is not None and "629.5 Hz" in shaken.predict.prompt
    past = by["Past the cut-off"]
    assert past.freq_hz > v.mesh_top_hz(past)
    note("Past the cut-off", "629.5 Hz", "700 Hz")
    ruler = v.medium(by["A ruler's overtones"])
    np.testing.assert_allclose(ruler.exact_hz(3), [9.28, 58.2, 163], rtol=2e-3)
    note("A ruler's overtones", "9.28 Hz", "58.2", "163 Hz")
    thick = by["A thick beam"]
    m = v.medium(thick)
    beam = Beam(m.length, m.depth, m.width)
    omega = 2 * math.pi * thick.freq_hz
    tim = brentq(lambda k: float(beam_omega(beam, k)) - omega, 1e-3, 500)
    assert tim == pytest.approx(17.0, abs=0.05) and math.sqrt(omega / m.speed) == pytest.approx(14.5, abs=0.05)
    note("A thick beam", "17.0 rad/m", "14.5")
    joint = by["A joint and a matched end"]
    q = joint.joint_ratio
    assert ((1 - q) / (1 + q), 2 / (1 + q)) == pytest.approx((-1 / 3, 2 / 3))
    note("A joint and a matched end", "−1/3", "two thirds")
    two = by["Two masses a cell"]
    lo, hi = v.gap_hz(v.medium(two), two.length / two.elements, two.cell_ratio)
    assert (lo, hi) == pytest.approx((363.5, 629.5), abs=0.05) and lo < two.freq_hz < hi
    note("Two masses a cell", "363.5 to 629.5 Hz", "500 Hz")
    plate = by["A plate's nodal lines"]
    modes = {(p.m, p.n): p.freq_hz for p in rect_modes(v.medium(plate), 8)}
    assert modes[(2, 2)] == pytest.approx(266.3, abs=0.05) and modes[(3, 2)] == pytest.approx(368.8, abs=0.05)
    note("A plate's nodal lines", "266.3 Hz", "368.8 Hz", "266 Hz")


def test_continuum_galerkin():
    """Galerkin on the page's string: one trial function x(L − x), then x²(L − x)² beside it, the matrices by
    quadrature (ε's weighted residual, integrated by parts: the stiffness ∫TN′N′, the mass ∫μNN)."""
    from scipy.integrate import quad
    from scipy.linalg import eigh

    from vib_tutorial.core.continuum import PRESETS

    c = PRESETS[0].continuum
    length, tension, mu = c.length, c.tension, c.line_density
    exact = c.exact_hz(1)[0]
    trial = [lambda x: x * (length - x), lambda x: (x * (length - x)) ** 2]
    slope = [lambda x: length - 2 * x, lambda x: 2 * x * (length - x) * (length - 2 * x)]

    def fundamental(n: int) -> float:
        k = np.array(
            [
                [quad(lambda x, i=i, j=j: tension * slope[i](x) * slope[j](x), 0, length)[0] for j in range(n)]
                for i in range(n)
            ]
        )
        m = np.array(
            [
                [quad(lambda x, i=i, j=j: mu * trial[i](x) * trial[j](x), 0, length)[0] for j in range(n)]
                for i in range(n)
            ]
        )
        return math.sqrt(eigh(k, m, eigvals_only=True)[0]) / (2 * math.pi)

    one = fundamental(1)
    assert one == pytest.approx(math.sqrt(10) * c.speed / length / (2 * math.pi))  # ω₁ = √10 c/L
    assert round(one, 2) == quoted("continuum", "82.95")
    assert round(100 * (one / exact - 1), 2) == quoted("continuum", "0.66 %")
    assert round(100 * (fundamental(2) / exact - 1), 4) == quoted("continuum", "0.0007 %")
