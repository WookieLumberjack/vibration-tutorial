"""The numbers `theory/self_excited.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_self_excited_trials():
    from vib_tutorial.core.self_excited import (
        Flutter,
        Galloping,
        VanDerPol,
        Viv,
        dominant_hz,
        galloping_branches,
        settled_amplitude,
    )

    v = VanDerPol()
    t, x, _ = v.simulate(60)
    assert settled_amplitude(x) == pytest.approx(0.0089, abs=0.00005)
    assert -v.eps / 2 == pytest.approx(-quoted("self_excited", "0.1"))
    t, x, _ = VanDerPol(eps=5.0).simulate(20)
    assert 1 / dominant_hz(x, t[1] - t[0]) == pytest.approx(1.84, abs=0.03)
    g = Galloping()
    assert g.onset == pytest.approx(quoted("self_excited", "3.81"), abs=0.005)
    U = np.linspace(4.0, 7.5, 351)
    pairs = [b for b in galloping_branches(g, U) if not b.stable]
    band = U[np.isfinite(pairs[0].amplitude)]
    assert (band.min(), band.max()) == pytest.approx((4.7, 7.0), abs=0.05)
    at6 = sorted(b.amplitude[0] / g.side for b in galloping_branches(g, np.array([6.0])) if b.stable)
    assert at6 == pytest.approx([quoted("self_excited", "0.51"), quoted("self_excited", "1.28")], abs=0.005)
    for start, want in ((0.001, 0.51), (0.12, 1.28)):
        _, y, _ = Galloping(speed=6.0, start=start).simulate(600)
        assert settled_amplitude(y) / g.side == pytest.approx(want, abs=0.01)
    _, y, _ = Galloping(speed=12.0).simulate(200)
    assert settled_amplitude(y) / g.side == pytest.approx(2.7, abs=0.05) and 12 / g.onset == pytest.approx(3.1, abs=0.1)
    viv = Viv()
    assert viv.mass_ratio == pytest.approx(quoted("self_excited", "10.2"), abs=0.05)
    assert viv.strouhal * 5.5 == pytest.approx(1.1)
    amp, freq = viv.sweep(np.array([4.0, 4.5, 5.5, 6.25, 6.5, 9.0]))
    assert amp[2] == pytest.approx(0.21, abs=0.005) and freq[2] == pytest.approx(1.0, abs=0.01)
    assert freq[1:4] == pytest.approx([1.0, 1.0, 1.0], abs=0.04) and abs(freq[4] - 1) > 0.04
    assert abs(freq[0] - 1) > 0.04
    assert amp[5] == pytest.approx(0.019, abs=0.0005) and freq[5] == pytest.approx(1.7, abs=0.02)
    # steady lift: coalescence, mass balance removes it
    f = Flutter()
    assert f.flutter_speed() == pytest.approx(quoted("self_excited", "20.7"), abs=0.05)
    assert f.divergence_speed() == pytest.approx(39, abs=0.5)
    fr, _ = f.modes(np.array([0.0, 20.0]))
    assert fr[0] == pytest.approx([quoted("self_excited", "2.93"), quoted("self_excited", "6.71")], abs=0.1)
    assert fr[1] == pytest.approx([3.6, 4.7], abs=0.05)
    undamped = Flutter(zeta=0.0)
    U0 = undamped.flutter_speed()
    assert U0 == pytest.approx(quoted("self_excited", "20.9"), abs=0.05)
    fr, _ = undamped.modes(np.array([1.0001 * U0]))
    assert fr[0] == pytest.approx([quoted("self_excited", "4.07")] * 2, abs=0.01)  # merged
    assert math.isnan(Flutter(x_cg=0.0).flutter_speed()) and math.isnan(Flutter(x_cg=-0.2).flutter_speed())
    assert Flutter(x_cg=0.1).flutter_speed() == pytest.approx(22.8, abs=0.05)
    # quasi-steady lift: the pitch-like mode alone, the frequencies apart; mass balance doesn't save it
    q = Flutter(quasi_steady=True)
    assert q.flutter_speed() == pytest.approx(quoted("self_excited", "19.1"), abs=0.05)
    fr, z = q.modes(np.array([19.0]))
    assert fr[0] == pytest.approx([quoted("self_excited", "3.4"), quoted("self_excited", "5.0")], abs=0.05)
    assert z[0, 0] == pytest.approx(0.1, abs=0.01) and z[0, 1] < 0.002  # the plunge damped, the pitch near zero
    assert q.at(x_cg=0.0).flutter_speed() == pytest.approx(quoted("self_excited", "17.7"), abs=0.05)


def test_self_excited_worked_example():
    """The Self-excited vibration page's worked example: each body on the page's defaults, against its runs."""
    from vib_tutorial.core import self_excited as se
    from vib_tutorial.view_models import live_self as ls
    from vib_tutorial.view_models.live_self import BELT, GALLOP, VIV, WING, defaults

    def settled(p, start=None):
        live = ls.LiveSelf(p)
        if start is not None:
            live.hold(p.rest + start)
            live.let_go()
        for _ in range(3000):
            live.advance(1.0)
            point = ls.amplitude_point(live)
            if point is not None:
                return point
        raise AssertionError("no steady swing")

    def tapped(p, start):
        live = ls.LiveSelf(p)
        live.hold(p.rest + start)
        live.let_go()
        while live.t < 60:
            live.advance(0.2)
            point = ls.onset_point(live)
            if point is not None:
                return point
        raise AssertionError("no onset")

    # the belt: slope −3.98, ζ −0.087, rest 6.63 mm, onset 0.204 m/s, stick-slip 7.47 mm at 2.92 Hz (3.18 Hz)
    p = defaults(BELT)
    b = p.belt()
    assert (p.mass, p.stiffness, p.damping, p.speed) == (1.0, 400.0, quoted("self_excited", "0.5"), 0.1)
    assert (p.static, p.kinetic, p.stribeck) == (
        quoted("self_excited", "0.4"),
        quoted("self_excited", "0.25"),
        quoted("self_excited", "0.05"),
    )
    assert b.normal == pytest.approx(quoted("self_excited", "9.81"), abs=0.005)
    assert p.static - p.kinetic == pytest.approx(quoted("self_excited", "0.15"))
    assert 9.81 * 0.15 / 0.05 * math.exp(-2) == pytest.approx(quoted("self_excited", "3.98"), abs=0.005)
    assert b.slope == pytest.approx(-3.98, abs=0.005)
    assert (0.5 - 3.98) / (2 * 20) == pytest.approx(-quoted("self_excited", "0.087"), abs=0.0005)
    assert b.zeta == pytest.approx(-0.087, abs=0.0005)
    assert tapped(p, 2e-5).zeta[0] == pytest.approx(-0.087, abs=0.0005)
    assert b.mu(p.speed) == pytest.approx(quoted("self_excited", "0.2703"), abs=0.00005)
    assert 1000 * b.rest == pytest.approx(quoted("self_excited", "6.63"), abs=0.005)
    assert 0.05 * math.log(9.81 * 0.15 / (0.5 * 0.05)) == pytest.approx(quoted("self_excited", "0.204"), abs=0.0005)
    assert b.onset == pytest.approx(0.204, abs=0.0005)
    swing = settled(p, 2e-5)
    assert 1000 * swing.amplitude == pytest.approx(quoted("self_excited", "7.47"), abs=0.005)
    assert swing.freq_hz == pytest.approx(quoted("self_excited", "2.92"), abs=0.005)
    assert p.natural_hz == pytest.approx(quoted("self_excited", "3.18"), abs=0.005)
    # van der Pol: ζ −0.1 at rest, 2 × 10 × √0.2 = 8.94 mm
    vdp = se.VanDerPol(1.0, quoted("self_excited", "0.2"), 0.01)
    assert -vdp.eps / 2 == pytest.approx(-quoted("self_excited", "0.1"))
    assert float(vdp.theory_amplitude(0.2)) * 1e3 == pytest.approx(quoted("self_excited", "8.94"), abs=0.005)
    # galloping: 0.628 against the wind's 0.989 at 6 m/s; U_g 3.81 m/s; 0.51 D, 0.91 D (unstable), 1.28 D; 0.50 D
    p = defaults(GALLOP)
    assert (p.side, p.mass, p.speed) == (0.1, 5.0, 6.0)
    assert (p.natural_hz, p.zeta) == pytest.approx((2.0, quoted("self_excited", "0.005")))
    assert 100 * p.zeta == pytest.approx(quoted("self_excited", "0.5 %"))
    g = se.Galloping(0.1, 5.0, 2.0, 0.005, 6.0)
    assert g.rho == quoted("self_excited", "1.225") and se.PARKINSON[0] == quoted("self_excited", "2.69")
    assert 2 * math.pi * 2 == pytest.approx(quoted("self_excited", "12.57"), abs=0.005)
    assert 2 * 5 * 0.005 * 4 * math.pi == pytest.approx(quoted("self_excited", "0.628"), abs=0.0005)
    assert p.damping == pytest.approx(0.628, abs=0.0005)
    assert 4 * 5 * 0.005 * 12.57 / (1.225 * 0.1 * 2.69) == pytest.approx(quoted("self_excited", "3.81"), abs=0.005)
    assert g.onset == pytest.approx(quoted("self_excited", "3.81"), abs=0.005)
    assert 0.5 * 1.225 * 6 * 0.1 * 2.69 == pytest.approx(quoted("self_excited", "0.989"), abs=0.0005)
    branches = se.galloping_branches(g, np.array([6.0]))
    found = sorted((float(b.amplitude[0]) / g.side, b.stable) for b in branches)
    assert [a for a, _ in found] == pytest.approx(
        [quoted("self_excited", "0.51"), quoted("self_excited", "0.91"), quoted("self_excited", "1.28")], abs=0.005
    )
    assert [s for _, s in found] == [True, False, True]
    assert settled(p, 4e-3).amplitude / p.side == pytest.approx(quoted("self_excited", "0.50"), abs=0.005)
    # vortex shedding: m* 10.2, m_a 1.96 kg/m, U_r 5, shedding at f_n; 0.19 D at 0.99 f_n
    p = defaults(VIV)
    assert (p.diameter, p.mass, p.speed) == (0.05, 20.0, quoted("self_excited", "0.25"))
    assert p.natural_hz == pytest.approx(1.0)
    v = se.Viv(0.05, 20.0, 1.0)
    assert v.strouhal == quoted("self_excited", "0.2") and v.gamma == quoted("self_excited", "0.8")
    assert v.mass_ratio == pytest.approx(quoted("self_excited", "10.2"), abs=0.05)
    assert p.added_mass == pytest.approx(quoted("self_excited", "1.96"), abs=0.005)
    assert (p.reduced, p.shedding_hz) == pytest.approx((5.0, 1.0))
    swing = settled(p)
    assert swing.amplitude / p.diameter == pytest.approx(quoted("self_excited", "0.19"), abs=0.005)
    assert swing.ratio(p) == pytest.approx(quoted("self_excited", "0.99"), abs=0.005)
    # the wing at rest: S 0.3, I 0.05625, k_h 3553, k_θ 79.94; 0.4725ω⁴ − 999.3ω² + 284 000 = 0 → 2.93, 6.71 Hz
    p = defaults(WING)
    assert (p.natural_hz, p.pitch_hz) == pytest.approx((3.0, 6.0), abs=0.0005)
    assert (p.x_cg, p.e, p.hardening) == (0.2, quoted("self_excited", "0.3"), 10.0)
    f = se.Flutter()
    assert (f.semichord, f.mass, f.radius) == (quoted("self_excited", "0.15"), 10.0, quoted("self_excited", "0.5"))
    M, _, K = f.matrices(0.0)
    assert M[0, 1] == pytest.approx(quoted("self_excited", "0.3"))
    assert M[1, 1] == pytest.approx(quoted("self_excited", "0.05625"))
    assert K[0, 0] == pytest.approx(3553, abs=0.5)
    assert K[1, 1] == pytest.approx(quoted("self_excited", "79.94"), abs=0.005)
    assert 10 * 0.05625 - 0.3**2 == pytest.approx(quoted("self_excited", "0.4725"))
    assert 3553 * 0.05625 + 79.94 * 10 == pytest.approx(quoted("self_excited", "999.3"), abs=0.05)
    assert 3553 * 79.94 == pytest.approx(284_000, abs=500)
    roots = np.sort(np.roots([0.4725, -999.3, 284_000.0]))
    assert np.sqrt(roots) / (2 * math.pi) == pytest.approx(
        [quoted("self_excited", "2.93"), quoted("self_excited", "6.71")], abs=0.005
    )
    # at 15 m/s a tap rings at 3.15 and 5.77 Hz, ζ 0.0092 and 0.0135
    assert p.speed == 15.0
    ring = tapped(p, 3e-3)
    assert ring.freq_hz == pytest.approx([quoted("self_excited", "3.15"), quoted("self_excited", "5.77")], abs=0.005)
    assert ring.zeta == pytest.approx([quoted("self_excited", "0.0092"), quoted("self_excited", "0.0135")], abs=0.0003)
    # divergence 39.2 m/s; steady flutter 20.7 m/s at 3.8 and 4.4 Hz (none with the cg on the axis); quasi-steady
    # 19.1 m/s at 3.4 and 5.0 Hz, 17.7 with the cg on the axis
    assert math.sqrt(79.94 / (2 * math.pi * 1.225 * 0.15**2 * 0.3)) == pytest.approx(
        quoted("self_excited", "39.2"), abs=0.05
    )
    assert f.divergence_speed() == pytest.approx(quoted("self_excited", "39.2"), abs=0.05)
    Uf = f.flutter_speed()
    assert Uf == pytest.approx(quoted("self_excited", "20.7"), abs=0.05)
    fr, _ = f.modes(np.array([0.999 * Uf]))
    assert fr[0] == pytest.approx([quoted("self_excited", "3.8"), quoted("self_excited", "4.4")], abs=0.05)
    assert math.isnan(f.at(x_cg=0.0).flutter_speed())
    q = f.at(quasi_steady=True)
    assert q.flutter_speed() == pytest.approx(quoted("self_excited", "19.1"), abs=0.05)
    fr, _ = q.modes(np.array([0.999 * q.flutter_speed()]))
    assert fr[0] == pytest.approx([3.4, 5.0], abs=0.05)
    assert q.at(x_cg=0.0).flutter_speed() == pytest.approx(quoted("self_excited", "17.7"), abs=0.05)
