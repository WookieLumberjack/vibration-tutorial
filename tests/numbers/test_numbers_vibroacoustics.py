"""The numbers `theory/vibroacoustics.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_vibroacoustics_trials():
    import math

    import numpy as np

    from vib_tutorial.core.beams_plates import Material, Plate, rect_modes
    from vib_tutorial.core.radiation import (
        AIR,
        band_edges,
        coincidence_dip,
        critical_frequency,
        maidanik,
        mass_law,
        modal_efficiency,
        point_drive,
        radiation_loss_factor,
        transmission_loss,
    )

    def sigma(m, n, f):
        return float(modal_efficiency(p, np.array([m]), np.array([n]), f)[0, 0])

    p = Plate()
    fc = critical_frequency(p)
    assert fc == pytest.approx(3990, abs=5) and AIR.c == 343
    # a corner mode
    f11 = rect_modes(p, 1)[0].freq_hz
    assert (f11, AIR.c / f11) == pytest.approx(
        (quoted("vibroacoustics", "66.6"), quoted("vibroacoustics", "5.2")), abs=0.05
    )
    assert sigma(1, 1, f11) == pytest.approx(0.037, abs=5e-4)
    f = np.geomspace(100, 5000, 400)
    s11 = np.array([sigma(1, 1, x) for x in f])
    assert f[np.argmax(s11 > 1)] == pytest.approx(450, rel=0.02) and AIR.c / 450 == pytest.approx(0.76, abs=0.005)
    assert (s11.max(), f[s11.argmax()]) == pytest.approx((1.28, 720), rel=0.02)
    # even modes, an edge mode
    modes = rect_modes(p, 10)
    assert (modes[4].m, modes[4].n, modes[4].freq_hz) == pytest.approx((2, 2, 266), abs=0.5)
    assert (sigma(2, 2, 100.0), sigma(1, 1, 100.0)) == pytest.approx((1.4e-5, 0.082), rel=0.03)
    f13 = modes[7].freq_hz
    assert (modes[7].m, modes[7].n, f13) == pytest.approx((1, 3, 435), abs=0.5)
    assert (3 * math.pi / p.b, math.pi / p.a, 2 * math.pi * f13 / AIR.c) == pytest.approx(
        (quoted("vibroacoustics", "23.6"), quoted("vibroacoustics", "5.2"), 7.98), abs=0.05
    )
    first = [sigma(md.m, md.n, md.freq_hz) for md in modes]
    assert first[7] == pytest.approx(0.059, abs=5e-4) and max(first) == first[7]
    # a point-driven panel
    freq = np.geomspace(20, 2.5 * fc, 700)
    d = point_drive(p, 0.01, (0.21, 0.13), freq)
    assert d.infinite_input == pytest.approx(565e-6, rel=0.002)

    def gap(centre):
        lo, hi = band_edges(np.array([centre]))
        sel = (freq >= lo[0]) & (freq < hi[0])
        return 10 * math.log10(d.input_power[sel].mean() / d.radiated_power[sel].mean())

    assert (gap(1000.0), gap(1000 * 10**0.8)) == pytest.approx((18, 11), abs=0.5)
    eta_rad = radiation_loss_factor(p, 1000.0)
    assert (float(maidanik(p, 1000.0)), eta_rad, 0.01 / eta_rad) == pytest.approx(
        (quoted("vibroacoustics", "0.054"), 1.5e-4, 66), rel=0.02
    )
    assert float(maidanik(p, 6300.0)) == pytest.approx(1.7, abs=0.05)
    # the mass law
    assert (p.surface_mass, float(mass_law(p, 500.0))) == pytest.approx(
        (quoted("vibroacoustics", "23.6"), quoted("vibroacoustics", "39.0")), abs=0.051
    )
    assert transmission_loss(p, 0.01, 500.0)[0] == pytest.approx(quoted("vibroacoustics", "33.8"), abs=0.05)
    # glass
    glass = Material(70e9, 0.22, 2500.0)
    window = Plate(1.2, 1.0, 0.010, glass)
    assert critical_frequency(window) == pytest.approx(1200, abs=5)
    f_dip, tl_dip = coincidence_dip(window, 0.01)
    assert (f_dip, tl_dip) == pytest.approx((1280, 19.2), rel=0.004)
    assert float(mass_law(window, 500.0)) == pytest.approx(39.5, abs=0.05)
    assert critical_frequency(Plate(1.2, 1.0, 0.004, glass)) == pytest.approx(2990, abs=5)
    assert coincidence_dip(Plate(1.2, 1.0, 0.004, glass), 0.01)[1] == pytest.approx(19.2, abs=0.05)
    # damping at coincidence
    assert (coincidence_dip(p, 0.01)[1], coincidence_dip(p, 0.1)[1]) == pytest.approx((26.1, 37.5), abs=0.05)
    assert (transmission_loss(p, 0.1, 2 * fc)[0], transmission_loss(p, 0.01, 2 * fc)[0]) == pytest.approx(
        (51.0, 41.3), abs=0.05
    )
    at = np.array([f11])  # ⟨v²⟩ at a resonance ∝ 1/η²; over a band ∝ 1/η
    light, damped = (point_drive(p, eta, (0.21, 0.13), at).mean_square_velocity[0] for eta in (0.01, 0.1))
    assert 10 * math.log10(light / damped) == pytest.approx(20, abs=0.2)
    heavy = point_drive(p, 0.1, (0.21, 0.13), freq)
    lo, hi = band_edges(np.array([2000.0]))
    sel = (freq >= lo[0]) & (freq < hi[0])
    ratio = d.mean_square_velocity[sel].mean() / heavy.mean_square_velocity[sel].mean()
    assert 10 * math.log10(ratio) == pytest.approx(10, abs=1)
    assert heavy.input_power[sel].mean() / d.input_power[sel].mean() == pytest.approx(1, abs=0.15)


def test_vibroacoustics_worked_example():
    import math

    import numpy as np

    from vib_tutorial.core.beams_plates import Plate, rect_modes
    from vib_tutorial.core.radiation import (
        AIR,
        band_edges,
        critical_frequency,
        maidanik,
        mass_law,
        radiation_loss_factor,
        transmission_loss,
    )
    from vib_tutorial.core.sea import plate_modal_density, room_modal_density
    from vib_tutorial.view_models.acoustics import AcousticsState, panel

    s = AcousticsState("", "")
    pn = panel(s)
    assert (pn.thickness, pn.plate.material.nu, pn.loss) == (
        quoted("vibroacoustics", "0.003"),
        quoted("vibroacoustics", "0.3"),
        quoted("vibroacoustics", "0.01"),
    )
    assert quoted("vibroacoustics", "0.5") == 0.5  # the room's T₆₀ (the notes' own)
    assert pn.a * pn.b == pytest.approx(quoted("vibroacoustics", "0.24"))
    p = Plate()
    assert (p.rigidity, p.surface_mass) == pytest.approx((519, quoted("vibroacoustics", "23.55")), abs=0.5)
    assert 210e9 * 0.003**3 / (12 * (1 - 0.3**2)) == pytest.approx(519, abs=0.5)
    fc = critical_frequency(p)
    assert 343**2 / (2 * math.pi) * math.sqrt(23.55 / 519) == pytest.approx(3990, abs=5)
    assert fc == pytest.approx(3990, abs=5) and 343 / fc == pytest.approx(0.086, abs=5e-4)
    assert rect_modes(p, 1)[0].freq_hz == pytest.approx(quoted("vibroacoustics", "66.6"), abs=0.05)
    n = plate_modal_density(p)
    lo, hi = band_edges(np.array([1000.0]))
    assert (lo[0], hi[0]) == pytest.approx((891, 1122), abs=0.5)
    assert 100 * (hi[0] - lo[0]) / 1000 == pytest.approx(
        quoted("vibroacoustics", "23 %"), abs=0.5
    )  # a third-octave's width
    assert n == pytest.approx(quoted("vibroacoustics", "0.0256"), abs=5e-5)
    assert n * (hi[0] - lo[0]) == pytest.approx(quoted("vibroacoustics", "5.9"), abs=0.05)
    assert sum(1 for m in rect_modes(p, 100) if lo[0] <= m.freq_hz < hi[0]) == 5
    p_in = 1 / (16 * math.sqrt(p.rigidity * p.surface_mass))
    assert p_in == pytest.approx(565e-6, abs=0.5e-6)
    assert 10 * math.log10(p_in / 1e-12) == pytest.approx(quoted("vibroacoustics", "87.5"), abs=0.05)
    mass = p.surface_mass * p.a * p.b
    energy = 565e-6 / (2 * math.pi * 1000 * 0.01)
    v2 = energy / mass
    assert (energy * 1e6, mass, v2 * 1e6, math.sqrt(v2) * 1e3) == pytest.approx(
        (
            quoted("vibroacoustics", "9.0"),
            quoted("vibroacoustics", "5.65"),
            quoted("vibroacoustics", "1.59"),
            quoted("vibroacoustics", "1.26"),
        ),
        rel=4e-3,
    )
    sigma = float(maidanik(p, 1000.0))
    assert sigma == pytest.approx(quoted("vibroacoustics", "0.054"), abs=5e-4)
    assert AIR.impedance == pytest.approx(415, abs=0.5)
    w = 415 * 0.24 * 0.054 * 1.59e-6
    assert w * 1e6 == pytest.approx(quoted("vibroacoustics", "8.6"), abs=0.05)
    assert 10 * math.log10(w / 1e-12) == pytest.approx(quoted("vibroacoustics", "69.3"), abs=0.05)
    assert 10 * math.log10(565e-6 / w) == pytest.approx(18, abs=0.5)
    eta_rad = radiation_loss_factor(p, 1000.0)
    assert (415 * 0.054 / (2 * math.pi * 1000 * 23.55), eta_rad) == pytest.approx(
        (quoted("vibroacoustics", "1.5") * 1e-4, quoted("vibroacoustics", "1.5") * 1e-4), abs=0.05e-4
    )
    assert 0.01 / eta_rad == pytest.approx(66, abs=0.5)
    x = 2 * math.pi * 500 * 23.55 / 830
    assert 10 * math.log10(1 + x * x) == pytest.approx(quoted("vibroacoustics", "39.0"), abs=0.05)
    assert float(mass_law(p, 500.0)) == pytest.approx(quoted("vibroacoustics", "39.0"), abs=0.05)
    assert 20 * math.log10(500 * p.surface_mass) - 42 == pytest.approx(quoted("vibroacoustics", "39.4"), abs=0.05)
    assert transmission_loss(p, 0.01, 500.0)[0] == pytest.approx(quoted("vibroacoustics", "33.8"), abs=0.05)
    # the room
    assert quoted("vibroacoustics", "0.161") == pytest.approx(24 * math.log(10) / AIR.c, abs=5e-4)  # Sabine's
    assert (0.161 * 50 / 0.5, 2.2 / (1000 * 0.5)) == pytest.approx(
        (quoted("vibroacoustics", "16.1"), quoted("vibroacoustics", "0.0044")), abs=1e-9
    )
    rooms = float(room_modal_density(50.0, 1000.0))
    assert rooms == pytest.approx(quoted("vibroacoustics", "15.6"), abs=0.05)
    assert rooms / n == pytest.approx(600, rel=0.02)
    # a double wall: two 10 kg/m² leaves 100 mm apart
    f0 = math.sqrt(AIR.rho * AIR.c**2 / 0.1 * (1 / 10 + 1 / 10)) / (2 * math.pi)
    assert f0 == pytest.approx(85, abs=0.5)


def test_sea_trials():
    from vib_tutorial.core.beams_plates import Plate
    from vib_tutorial.core.radiation import critical_frequency
    from vib_tutorial.core.sea import (
        Network,
        Oscillators,
        coupling_beta,
        junction_transmission,
        network,
        oscillator_pair,
    )

    # two oscillators share power
    osc = Oscillators()
    r = oscillator_pair(osc, 1.0, 0.5)
    assert (r.E1, r.E2, r.flow) == pytest.approx((0.0396, 0.0366, 0.00593), abs=6e-5)
    assert coupling_beta(osc) == pytest.approx(2.01, abs=0.005)
    # tuned
    tuned = coupling_beta(Oscillators(f2=100.0))
    assert tuned == pytest.approx(26.2, abs=0.05)
    assert tuned / coupling_beta(osc) == pytest.approx(13, abs=0.1)
    assert coupling_beta(Oscillators(f2=150.0)) == pytest.approx(0.070, abs=0.0005)
    assert Oscillators(f2=100.0).deltas == pytest.approx((25.1, 12.6), abs=0.05)
    # strong coupling
    strong = Oscillators(f2=100.0, zeta1=0.002, zeta2=0.002)
    assert coupling_beta(strong) == pytest.approx(196, abs=0.5)
    assert strong.deltas[0] == pytest.approx(2.51, abs=0.005)
    one = oscillator_pair(strong, 1.0, 0.0)
    assert one.E2 / one.E1 == pytest.approx(0.987, abs=0.0005)
    assert one.flow == pytest.approx(0.497, abs=0.0005)

    p1, p2 = Plate(), Plate(0.5, 0.4, 0.002)
    at = np.array([1000.0])

    def band(plate2, loss2=0.01):
        res = network(Network(p1, plate2, 0.01, loss2, 0.4), at)
        e, n = res.energy[0], res.density[0]
        return dict(
            share=(e[1] / n[1]) / (e[0] / n[0]),
            v2=10 * math.log10(res.velocity[0, 1] / res.velocity[0, 0]),
            spl=10 * math.log10(res.pressure[0] / 4e-10),
            by2=res.flow[0, 1, 2] / (res.flow[0, 0, 2] + res.flow[0, 1, 2]),
            eta=res.eta[0],
        )

    # plates at a corner
    assert junction_transmission(p1, p2, 1000.0) == pytest.approx(0.279, abs=0.0005)
    b = band(p2)
    assert (b["eta"][0, 1], b["eta"][1, 0]) == pytest.approx((0.00809, 0.00647), abs=6e-6)
    assert b["v2"] == pytest.approx(-0.57, abs=0.005)
    assert b["share"] == pytest.approx(0.39, abs=0.005)
    assert b["spl"] == pytest.approx(63.1, abs=0.05)
    assert b["by2"] == pytest.approx(0.281, abs=0.0005)
    # equipartition
    e = band(p2, 1e-4)
    assert e["share"] == pytest.approx(0.967, abs=0.0005)
    assert e["v2"] == pytest.approx(3.4, abs=0.05)
    assert e["spl"] == pytest.approx(66.2, abs=0.05)
    assert band(p2, 0.1)["share"] == pytest.approx(0.061, abs=0.0005)
    # a heavy wall
    wall = Plate(0.5, 0.4, 0.010)
    assert junction_transmission(p1, wall, 1000.0) == pytest.approx(0.037, abs=0.0005)
    h = band(wall)
    assert h["v2"] == pytest.approx(-16.2, abs=0.05)
    assert h["by2"] == pytest.approx(0.458, abs=0.0005)
    assert h["spl"] == pytest.approx(65.7, abs=0.05)
    assert critical_frequency(wall) == pytest.approx(1200, abs=5)
