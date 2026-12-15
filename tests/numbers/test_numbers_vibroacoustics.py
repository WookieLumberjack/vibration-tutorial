"""The numbers `theory/vibroacoustics.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def _steady(state):
    from vib_tutorial.view_models import acoustics as v

    run = v.live(state)
    return run, run.measured(run.steady_phasors())


def _band(centre, points=200):
    """The shaker's point at the defaults' spot, over a third-octave band: the input, radiated power and ⟨v²⟩
    averaged over it (the steady response at each frequency)."""
    from dataclasses import replace

    from vib_tutorial.core.radiation import band_edges
    from vib_tutorial.course.acoustics_trials import OPENING

    lo, hi = band_edges(np.array([centre]))
    rows = [_steady(replace(OPENING, freq=float(f)))[1] for f in np.geomspace(lo[0], hi[0], points)]
    return tuple(float(np.mean([getattr(p, k) for p in rows])) for k in ("power_in", "radiated", "v2"))


def test_vibroacoustics_notes():
    from dataclasses import replace

    from vib_tutorial.core.beams_plates import Plate, rect_modes
    from vib_tutorial.core.radiation import AIR, maidanik, mass_law, modal_efficiency
    from vib_tutorial.core.sea import (
        Network,
        Oscillators,
        coupling_beta,
        junction_transmission,
        network,
        oscillator_pair,
    )
    from vib_tutorial.course.acoustics_trials import OPENING
    from vib_tutorial.view_models import acoustics as v
    from vib_tutorial.view_models.live_acoustics import SETTLE, STEADY, Kind

    # the panel, live
    run, point = _steady(OPENING)
    assert run.m.size == 289
    periods = run.settle_time() * run.drive.freq_hz
    assert periods == pytest.approx(SETTLE / (math.pi * quoted("vibroacoustics", "0.01")))
    assert (round(periods), run.settle_time()) == pytest.approx((223, quoted("vibroacoustics", "0.45")), abs=0.005)
    assert 100 * STEADY == quoted("vibroacoustics", "0.4 %")
    assert v.SWEEP[0] == 100 and v.SWEEP[-1] / 1000 == pytest.approx(quoted("vibroacoustics", "7.94"), abs=0.005)
    # a corner mode alone at its resonance, and the sweep about Maidanik
    p = Plate()
    f11 = rect_modes(p, 1)[0].freq_hz
    sigma11 = float(modal_efficiency(p, np.array([1]), np.array([1]), f11)[0, 0])
    assert sigma11 == pytest.approx(0.0369, abs=5e-5)
    swept = [_steady(replace(OPENING, freq=f))[1] for f in v.SWEEP]
    pin = 1 / (16 * math.sqrt(p.rigidity * p.surface_mass))
    off = np.array([10 * math.log10(q.sigma / float(maidanik(p, q.freq_hz))) for q in swept])
    low = np.array(v.SWEEP) < 1000
    assert np.abs(off[low]).max() == pytest.approx(7, abs=0.1) and np.abs(off[~low]).max() < 3.5
    swing = np.array([10 * math.log10(q.power_in / pin) for q in swept])
    assert (swing.min(), swing.max()) == pytest.approx((-15, 5), abs=0.35)
    # over the 1 kHz band
    p_in, w, v2 = _band(1000.0)
    assert w / (AIR.impedance * p.a * p.b * v2) == pytest.approx(quoted("vibroacoustics", "0.057"), abs=5e-4)
    assert float(maidanik(p, 1000.0)) == pytest.approx(quoted("vibroacoustics", "0.054"), abs=5e-4)
    assert p_in / pin == pytest.approx(quoted("vibroacoustics", "0.95"), abs=0.005)
    assert 100 * w / p_in == pytest.approx(quoted("vibroacoustics", "1.5 %"), abs=0.05)
    assert 10 * math.log10(p_in / w) == pytest.approx(quoted("vibroacoustics", "18.2"), abs=0.05)
    # sound, straight on at 500 Hz: the forced wave
    _, sound = _steady(replace(OPENING, kind=Kind.SOUND))
    assert (sound.tl, float(mass_law(p, 500.0)), sound.sigma) == pytest.approx(
        (quoted("vibroacoustics", "38.3"), quoted("vibroacoustics", "39.0"), quoted("vibroacoustics", "0.46")),
        abs=0.05,
    )
    assert sound.sigma > 10 * point.sigma  # the shaker's resonant motion: a few hundredths
    # two oscillators
    osc = Oscillators()
    assert (osc.f1, osc.f2, osc.zeta1, osc.zeta2, osc.coupling) == (
        100,
        110,
        quoted("vibroacoustics", "0.02"),
        quoted("vibroacoustics", "0.01"),
        1 / 20,
    )
    beta = coupling_beta(osc)
    r = oscillator_pair(osc, 1.0, 0.0)
    assert beta == pytest.approx(quoted("vibroacoustics", "2.01"), abs=0.005)
    assert (r.E1, r.E2, r.flow) == pytest.approx(
        (
            quoted("vibroacoustics", "0.0372"),
            quoted("vibroacoustics", "0.0047"),
            quoted("vibroacoustics", "0.0653"),
        ),
        abs=5e-5,
    )
    assert beta * (r.E1 - r.E2) == pytest.approx(r.flow, rel=1e-3) and r.lost2 == pytest.approx(r.flow)
    tuned = coupling_beta(Oscillators(f2=100.0))
    assert (tuned, tuned / beta) == pytest.approx((quoted("vibroacoustics", "26.2"), 13), abs=0.05)
    # two plates at a corner, and a room
    p2 = Plate(0.5, 0.4, 0.002)
    assert junction_transmission(p, p2, 1000.0) == pytest.approx(quoted("vibroacoustics", "0.279"), abs=5e-4)

    def share(loss2):
        res = network(Network(p, p2, 0.01, loss2, 0.4), np.array([1000.0]))
        e, n = res.energy[0], res.density[0]
        return (e[1] / n[1]) / (e[0] / n[0])

    assert Network(p, p2, 0.01, 0.01, 0.4).volume == 50
    assert (share(0.01), share(1e-4), share(quoted("vibroacoustics", "0.1"))) == pytest.approx(
        (quoted("vibroacoustics", "0.39"), quoted("vibroacoustics", "0.967"), quoted("vibroacoustics", "0.061")),
        abs=5e-4,
    )


def test_vibroacoustics_worked_example():
    import math
    from dataclasses import replace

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
    from vib_tutorial.view_models import acoustics as v
    from vib_tutorial.view_models.acoustics import AcousticsState, panel
    from vib_tutorial.view_models.live_acoustics import Kind, pace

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
    assert AIR.c / rect_modes(p, 1)[0].freq_hz == pytest.approx(quoted("vibroacoustics", "5.2"), abs=0.05)
    assert p.surface_mass == pytest.approx(quoted("vibroacoustics", "23.6"), abs=0.051)  # 23.55, rounded up
    n = plate_modal_density(p)
    lo, hi = band_edges(np.array([1000.0]))
    assert (lo[0], hi[0]) == pytest.approx((891, 1122), abs=0.5)
    assert 100 * (hi[0] - lo[0]) / 1000 == pytest.approx(
        quoted("vibroacoustics", "23 %"), abs=0.5
    )  # a third-octave's width
    assert n == pytest.approx(quoted("vibroacoustics", "0.0256"), abs=5e-5)
    assert n * (hi[0] - lo[0]) == pytest.approx(quoted("vibroacoustics", "5.9"), abs=0.05)
    assert sum(1 for m in rect_modes(p, 100) if lo[0] <= m.freq_hz < hi[0]) == 5
    # the 500 Hz point, as the readout gives it
    run, pt = _steady(s)
    assert (pt.freq_hz, run.drive.at) == (500, (quoted("vibroacoustics", "0.35"), quoted("vibroacoustics", "0.33")))
    live = v.live(s)  # a real dwell: what the readout says once it lands
    while not live.landed:
        live.advance(5 * pace(live.panel, live.drive))
    assert "its sound power 67.2 dB re 1 pW, σ = 0.0288, η<sub>rad</sub> = 0.000162 (η = 0.01)" in v.readout(live)
    assert math.sqrt(pt.v2) * 1e3 == pytest.approx(quoted("vibroacoustics", "1.35"), abs=0.005)
    assert pt.level == pytest.approx(quoted("vibroacoustics", "67.2"), abs=0.05)
    assert pt.sigma == pytest.approx(quoted("vibroacoustics", "0.0288"), abs=0.5e-4)
    assert pt.eta_rad == pytest.approx(quoted("vibroacoustics", "0.000162"), abs=0.5e-6)
    mass5 = p.surface_mass * p.a * p.b
    assert (pt.v2 * 1e6, mass5) == pytest.approx(
        (quoted("vibroacoustics", "1.83"), quoted("vibroacoustics", "5.65")), abs=0.005
    )
    assert mass5 * pt.v2 * 1e6 == pytest.approx(quoted("vibroacoustics", "10.4"), abs=0.05)
    assert (pt.power_in * 1e6, pt.dissipated / pt.power_in) == pytest.approx((332, 1), abs=0.5)
    assert pt.radiated * 1e6 == pytest.approx(quoted("vibroacoustics", "5.27"), abs=0.005)
    assert 100 * pt.radiated / pt.power_in == pytest.approx(quoted("vibroacoustics", "1.6 %"), abs=0.05)
    assert pt.eta_rad == pytest.approx(pt.radiated / (2 * math.pi * 500 * mass5 * pt.v2), rel=1e-9)
    assert 0.01 / pt.eta_rad == pytest.approx(62, abs=0.5)
    assert float(maidanik(p, 500.0)) == pytest.approx(quoted("vibroacoustics", "0.036"), abs=5e-4)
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
    _, sound = _steady(replace(s, kind=Kind.SOUND))
    assert sound.tl == pytest.approx(quoted("vibroacoustics", "38.3"), abs=0.05)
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
