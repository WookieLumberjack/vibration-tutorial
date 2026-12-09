"""The numbers `theory/jeffcott.html` and `theory/rotor_notes.html` (the old rotor page's) quote, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_rotor_equations_of_motion():
    """Jeffcott rotor's part 2: the gyroscopic split, K_shaft, the beam elements and the eigenproblem."""
    from vib_tutorial.core.rotor import POISSON, STEEL, Bearing, RotorSystem, beam_mass, beam_stiffness
    from vib_tutorial.core.rotor_modes import whirl_modes

    s = RotorSystem()
    d, L = s.diameter, s.length
    inertia, area = math.pi * d**4 / 64, math.pi * d**2 / 4
    ei = s.youngs * inertia
    assert round(ei, 2) == quoted("jeffcott", "98.17")
    assert (s.ip, s.id) == (1.25e-3, quoted("jeffcott", "6.25") * 1e-4)
    # The disk's own tilt on rigid bearings: k_θ = 12EI/L, the θx entry of K_shaft.
    k_theta = 12 * ei / L
    ks = s.shaft_stiffness()
    assert round(k_theta) == 2356 and ks[2, 2] == pytest.approx(k_theta)
    assert round(math.sqrt(k_theta / s.id) / (2 * math.pi), 1) == quoted("jeffcott", "309.0")
    rpm = 2 * math.pi / 60
    w = 6000 * rpm
    assert round(s.ip * w, 3) == quoted("jeffcott", "0.785")

    def split(ip: float) -> tuple[float, float]:
        a = ip * w
        r = math.sqrt(a * a + 4 * s.id * k_theta)
        return (a + r) / (2 * s.id) / (2 * math.pi), (r - a) / (2 * s.id) / (2 * math.pi)

    rigid = Bearing(kx=1e10, ky=1e10, cx=100.0, cy=100.0, mass=0.1)
    for ip, fw, bw in (
        (s.ip, quoted("jeffcott", "424.8"), quoted("jeffcott", "224.8")),
        (s.id, quoted("jeffcott", "363.0"), quoted("jeffcott", "263.0")),
    ):
        assert [round(f, 1) for f in split(ip)] == [fw, bw]
        m = whirl_modes(s.with_(bearing_a=rigid, bearing_b=rigid, ip=ip), w)
        tilt = sorted((round(f, 1), wr > 0) for f, wr in zip(m.freq_hz, m.whirl, strict=True) if 100 < f < 1000)
        assert tilt == [(bw, False), (fw, True)]
        assert round(fw - bw) == round(ip / s.id * w / (2 * math.pi))  # 200 Hz, then 100 Hz
    # K_shaft on the defaults, in kN/m, kN/rad and kN·m/rad; a rigid shift takes no force.
    assert [round(ks[i, j] / 1e3, 3) for i, j in ((0, 0), (1, 1), (0, 2), (2, 2))] == [18.85, 37.699, 4.712, 2.356]
    assert round(ks[1, 1]) == round(48 * ei / L**3) == 37699
    assert round(ks[1, 1] / 1e3, 2) == quoted("jeffcott", "37.70")  # on x_D, in kN/m
    # the ramp's gyroscopic term I_p Ω̇ θ left out, against the disk's tilt stiffness, at 5000 rpm/s
    assert round(100 * s.ip * 5000 * rpm / k_theta, 2) == quoted("jeffcott", "0.03 %")
    assert np.allclose(ks @ [1, 1, 0, 1], 0.0, atol=1e-9)
    # The beam elements on the defaults with shaft mass.
    sm = s.with_(density=STEEL)
    le = L / sm.elements
    assert (sm.elements, 1e3 * le) == (8, quoted("jeffcott", "62.5"))
    assert round(12 * ei / le**3 / 1e6, 2) == quoted("jeffcott", "4.83")
    rho_a, rho_i = STEEL * area, STEEL * inertia
    assert round(rho_a, 4) == quoted("jeffcott", "0.6165")
    mt, mr = beam_mass(rho_a, rho_i, le)
    shift = np.array([1.0, 0.0, 1.0, 0.0])
    assert round(shift @ mt @ shift, 4) == quoted("jeffcott", "0.0385")
    assert round(8 * shift @ mt @ shift, 3) == quoted("jeffcott", "0.308")
    assert np.allclose(beam_stiffness(ei, le) @ shift, 0.0)
    assert round(100 * mr[0, 0] / mt[0, 0], 2) == quoted("jeffcott", "0.52 %")
    assert round(100 * mr[1, 1] / mt[1, 1], 1) == quoted("jeffcott", "2.2 %")
    assert round(2 * rho_i * L * 1e6, 2) == quoted("jeffcott", "3.85")
    assert round(100 * 2 * rho_i * L / s.ip, 1) == quoted("jeffcott", "0.3 %")
    kappa = 6 * (1 + POISSON) / (7 + 6 * POISSON)
    assert round(kappa, 3) == quoted("jeffcott", "0.886")

    def phi(length: float) -> float:
        return 1.5 * (1 + POISSON) / kappa * (d / length) ** 2

    shear = s.youngs / (2 * (1 + POISSON))
    assert phi(le) == pytest.approx(12 * ei / (kappa * shear * area * le**2))
    assert round(phi(le), 3) == quoted("jeffcott", "0.056") and round(phi(L), 5) == quoted("jeffcott", "0.00088")
    assert 1 - 1 / math.sqrt(1 + phi(L)) < quoted("jeffcott", "0.05 %") / 100  # shear: the critical's change
    assert (2 * 2 * (sm.elements + 1), sm.n_dof, sm.n_states) == (36, 12, 24)
    # The eigenproblem at 3000 rpm: the first pair, the conical mode, and the spin reversed.
    w = 3000 * rpm
    lam = np.linalg.eigvals(s.state_matrix(w))
    first = lam[np.argmin(np.abs(lam))]
    assert (round(first.real, 3), round(abs(first.imag), 1)) == (
        -quoted("jeffcott", "7.714"),
        quoted("jeffcott", "165.9"),
    )
    assert round(abs(first.imag) / (2 * math.pi), 2) == quoted("jeffcott", "26.40")
    assert round(-first.real / abs(first), 4) == quoted("jeffcott", "0.0464")
    assert s.n_states == 16
    for sign, back in ((1, 271.5), (-1, 368.0)):
        m = whirl_modes(s, sign * w)
        conical = {round(f, 1): wr > 0 for f, wr in zip(m.freq_hz, m.whirl, strict=True) if f > 200}
        assert conical == {quoted("jeffcott", "271.5"): sign < 0, quoted("jeffcott", "368.0"): sign > 0}, back
    # Left eigenvectors at Ω are the right ones at −Ω (M, C, K symmetric; G, H skew).
    M, C, G, K = s.matrices()
    H = s.circulatory()
    lm, vm = np.linalg.eig(s.state_matrix(-w))
    for j in range(lm.size):
        chi = vm[: s.n_dof, j]
        D = lm[j] ** 2 * M + lm[j] * (C + w * G) + K + w * H
        assert np.linalg.norm(chi @ D) <= 1e-9 * np.linalg.norm(D) * np.linalg.norm(chi)


def test_rotor_worked_example():
    """Jeffcott rotor's worked example on the defaults, and the squeeze-film and rolling-bearing figures."""
    from vib_tutorial.core.rotor import XD, RotorSystem
    from vib_tutorial.core.rotor_modes import campbell, synchronous_response, whirl_modes

    s = RotorSystem()
    rpm = 60 / (2 * math.pi)
    ei = s.youngs * math.pi * s.diameter**4 / 64
    ks = 48 * ei / s.length**3
    assert round(ei, 2) == quoted("jeffcott", "98.17") and round(ks) == 37699 == round(s.disc_stiffness)
    kb = s.bearing_a.kx
    keq = 1 / (1 / ks + 1 / (2 * kb))
    wc = math.sqrt(keq / s.disc_mass)
    assert (kb, round(keq), round(wc, 2), round(wc * rpm)) == (50000.0, 27378, quoted("jeffcott", "165.46"), 1580)
    assert round(wc, 1) == quoted("jeffcott", "165.5")
    assert s.bearing_a.mass == s.bearing_b.mass == quoted("rotor_notes", "0.1")  # the journals' 0.1 kg
    crit = campbell(s, 3000 / rpm, n_speeds=121, n_modes=4).criticals
    assert {round(w * rpm) for w, _, _ in crit} == {1584}
    m = whirl_modes(s, 0.0)
    assert [round(f, 2) for f in m.freq_hz[:2]] == [
        quoted("jeffcott", "26.40"),
        quoted("jeffcott", "26.40"),
    ]
    assert round(m.zeta[0], 4) == quoted("jeffcott", "0.0464")
    zeta = 0.0464
    assert round(2 * math.pi * zeta / math.sqrt(1 - zeta**2), 3) == quoted("jeffcott", "0.292")
    e = 20.0  # µm
    assert s.unbalance == pytest.approx(e * 1e-6)
    assert round(s.disc_mass * s.unbalance * (3000 / rpm) ** 2, 2) == quoted("jeffcott", "1.97")
    for speed, r, amp, lag, page_amp, page_lag in (
        (
            3000,
            quoted("jeffcott", "1.894"),
            quoted("jeffcott", "27.7"),
            quoted("jeffcott", "176.1"),
            quoted("jeffcott", "28.0"),
            quoted("jeffcott", "175.9"),
        ),
        (
            500,
            quoted("jeffcott", "0.3157"),
            quoted("jeffcott", "2.21"),
            quoted("jeffcott", "1.9"),
            2.22,
            quoted("jeffcott", "1.8"),
        ),
    ):
        assert round(speed / 1584, 4 if r < 1 else 3) == r
        assert round(e * r * r / math.sqrt((1 - r * r) ** 2 + (2 * zeta * r) ** 2), 2 if amp < 10 else 1) == amp
        assert round(math.degrees(math.atan2(2 * zeta * r, 1 - r * r)), 1) == lag
        X = synchronous_response(s, np.array([speed / rpm]))[0, XD]
        assert round(abs(X) * 1e6, 2 if page_amp < 10 else 1) == page_amp
        if speed == 500:
            assert round(abs(X) * 1e6, 1) == quoted("jeffcott", "2.2")  # "the disk whirls 2.2 µm at 500 rpm"
        assert round(-math.degrees(np.angle(X)), 1) == page_lag
    assert round(e / (2 * zeta)) == 216
    X = synchronous_response(s, np.array([1584 / rpm]))[0, XD]
    assert round(abs(X) * 1e6) == 217 and round(-math.degrees(np.angle(X))) == 88
    assert abs(216 / 217 - 1) < quoted("rotor_notes", "1 %") / 100  # e/2ζ, within 1 % of the peak
    first = np.linalg.eigvals(s.state_matrix(3000 / rpm))
    first = first[np.argmin(np.abs(first))]
    assert (round(first.real, 3), round(abs(first.imag), 1)) == (
        -quoted("jeffcott", "7.714"),
        quoted("jeffcott", "165.9"),
    )
    # A squeeze-film damper: πηRL³/(2c³(1 − ε²)^1.5).
    eta, radius, length, clearance = 0.02, 0.05, 0.02, 0.2e-3

    def squeeze(eps: float) -> float:
        return math.pi * eta * radius * length**3 / (2 * clearance**3 * (1 - eps**2) ** 1.5)

    assert (round(squeeze(0.0)), round(squeeze(quoted("rotor_notes", "0.5")))) == (1571, 2418)
    assert round(squeeze(0.0) / 100) == 16
    # Rolling bearings: stiffness ∝ load^(1/3) for balls, ^0.1 for rollers.
    assert round(100 * (2 ** (1 / 3) - 1)) == quoted("rotor_notes", "26 %")
    assert round(100 * (2**0.1 - 1)) == quoted("rotor_notes", "7 %")
    assert 1 - quoted("rotor_notes", "0.9") == pytest.approx(0.1)  # a roller's deflection: load^0.9


def test_rotor_damping_and_measuring():
    """Jeffcott rotor's support damping trial, the run-up's ramp against 2ζ², and the overhung rotor's waterfall."""
    from vib_tutorial.core.rotor import Bearing, RotorSystem
    from vib_tutorial.core.rotor_modes import whirl_modes
    from vib_tutorial.core.rotor_presets import rotor_presets
    from vib_tutorial.core.rotor_simulator import RPM

    def first_zeta(c: float) -> float:
        b = Bearing(cx=c, cy=c)
        return float(whirl_modes(RotorSystem(bearing_a=b, bearing_b=b), 0.0).zeta[0])

    zeta = first_zeta(100.0)
    assert round(zeta, 3) == quoted("rotor_notes", "0.046")
    assert round(first_zeta(400.0), 3) == quoted("jeffcott", "0.089")
    assert round(first_zeta(10_000.0), 3) == quoted("jeffcott", "0.005")  # the journals locked
    assert round(2 * zeta**2, 4) == quoted("jeffcott", "0.0043")
    wc = 2 * math.pi * whirl_modes(RotorSystem(), 0.0).freq_hz[0]
    for rate, ratio, digits in (
        (100, quoted("jeffcott", "0.0004"), 4),
        (500, quoted("jeffcott", "0.0019"), 4),
        (5000, quoted("rotor_notes", "0.019"), 3),
    ):
        assert round((rate / RPM) / wc**2, digits) == ratio  # Ω̇/ω_c²
    # The overhung rotor's first mode from rest to 2,500 rpm, as the taps trace it.
    overhung = next(p for p in rotor_presets() if p.name == "Overhung rotor").system
    back, forward = whirl_modes(overhung, 2500.0 / RPM).freq_hz[:2]
    assert (round(back, 1), round(forward, 1)) == (quoted("rotor_notes", "5.6"), quoted("rotor_notes", "25.5"))
    assert round(200 * 0.5 / 60, 1) == quoted("rotor_notes", "1.7")  # Ω̇T_b: 100 rpm over a 0.5 s block


def test_the_numbers_the_jeffcott_notes_share_with_the_old_pages():
    """The decimals `jeffcott.html` prints that the old rotor page's notes print too (the tests above tie those):
    the journals, the damping, the run-up's fastest ramp, the overhung disk at rest, the off-center disk, the
    one-mass estimate at the critical."""
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.core.rotor_modes import whirl_modes
    from vib_tutorial.core.rotor_presets import rotor_presets
    from vib_tutorial.core.rotor_simulator import RPM

    s = RotorSystem()
    assert s.bearing_a.mass == quoted("jeffcott", "0.1")  # the journals' 0.1 kg (and API 684's δ ≥ 0.1)
    first = whirl_modes(s, 0.0)
    assert round(first.zeta[0], 3) == quoted("jeffcott", "0.046")
    assert round(first.freq_hz[0], 1) == quoted("jeffcott", "26.4")
    wc = 2 * math.pi * first.freq_hz[0]
    assert round((5000 / RPM) / wc**2, 3) == quoted("jeffcott", "0.019")  # Ω̇/ω_c² at 5000 rpm/s
    presets = {p.name: p.system for p in rotor_presets()}
    assert whirl_modes(presets["Overhung rotor"], 0.0).freq_hz[0] == pytest.approx(quoted("jeffcott", "14.5"), abs=0.05)
    assert presets["Off-center disk"].position == quoted("jeffcott", "0.3")  # a/L
    assert abs(216 / 217 - 1) < quoted("jeffcott", "1 %") / 100  # e/2ζ, within 1 % of the peak
    assert quoted("jeffcott", "0.5") == 0.5  # the trial's 0.5 g, the skew's 0.5° (checked in test_rotor_balance)
