"""The numbers `theory/active_control.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted
from scipy.optimize import brentq


def test_active_control_worked_example():
    """The Active control page's worked example: the uniform chain under velocity feedback, spillover, lag, a TMD,
    skyhook, and the state feedback, observer, positive position feedback and shunt examples."""
    from vib_tutorial.core import active_control as ac
    from vib_tutorial.core.modal import normal_modes
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.course.active_control_trials import TRIALS

    chain = ChainSystem.uniform(4)
    for got, want in zip(TRIALS[0].system().matrices(), chain.matrices(), strict=True):
        assert np.allclose(got, want)
    assert np.allclose(chain.damping, 2.0)
    # the modes: 1.105 … 5.982 Hz, 1.74 … 9.40 %; shapes at m4 0.657, −0.577, 0.429, −0.228 (m1 positive)
    M, _, K = chain.matrices()
    w2, phi = normal_modes(K, M, first_moving=True)
    w = np.sqrt(w2)
    assert w / (2 * math.pi) == pytest.approx(
        [
            quoted("active_control", "1.105"),
            quoted("active_control", "3.183"),
            quoted("active_control", "4.877"),
            quoted("active_control", "5.982"),
        ],
        abs=0.0005,
    )
    open_loop = ac.oscillating_poles(ac.closed_loop(chain, None)[0])
    assert [p.zeta for p in open_loop] == pytest.approx(
        [0.0174, quoted("active_control", "0.05"), 0.0766, 0.0940], abs=0.00005
    )
    shown = [
        quoted("active_control", "1.74"),
        quoted("active_control", "5.00"),
        quoted("active_control", "7.66"),
        quoted("active_control", "9.40 %"),
    ]
    assert [100 * p.zeta for p in open_loop] == pytest.approx(shown, abs=0.005)
    assert np.all(phi[0] > 0)  # the first mass moving positive, the same on every platform
    assert phi[3] == pytest.approx(
        [
            quoted("active_control", "0.657"),
            -quoted("active_control", "0.577"),
            quoted("active_control", "0.429"),
            -quoted("active_control", "0.228"),
        ],
        abs=0.0005,
    )
    assert w[1] == pytest.approx(20.0)
    assert phi[3, 1] ** 2 == pytest.approx(1 / 3)
    # velocity feedback at the tip, g = 20: mode 2 0.167 → 0.217 (page 0.214); mode 1 0.622 → 0.639 (page 0.719)
    tip = ac.Controller(3, 3, 20.0)
    est = ac.modal_damping_estimate(chain, tip)
    assert 20 * (1 / 3) / (2 * 20) == pytest.approx(quoted("active_control", "0.167"), abs=0.0005)
    assert est[1] == pytest.approx(quoted("active_control", "0.167"), abs=0.0005)
    assert 0.05 + est[1] == pytest.approx(quoted("active_control", "0.217"), abs=0.0005)  # with its own damping
    assert 20 * 0.657**2 / (2 * 2 * math.pi * 1.105) == pytest.approx(quoted("active_control", "0.622"), abs=0.0005)
    assert 0.0174 + 0.622 == pytest.approx(quoted("active_control", "0.639"), abs=0.0005)
    closed = ac.oscillating_poles(ac.closed_loop(chain, tip)[0])
    assert closed[0].zeta == pytest.approx(quoted("active_control", "0.719"), abs=0.0005)
    assert closed[1].zeta == pytest.approx(quoted("active_control", "0.214"), abs=0.0005)
    # mode 1 turns overdamped at 25.6 N·s/m
    ringing = [len(ac.oscillating_poles(ac.closed_loop(chain, ac.Controller(3, 3, g))[0])) for g in (25.5, 25.7)]
    assert ringing == [4, 3]
    assert quoted("active_control", "25.6") == pytest.approx(25.6)
    # position feedback at the tip, k_p = 40: mode 1's ω² 48.2 → 65.5, 1.288 Hz (page 1.280), ζ 1.49 % (page 1.52 %)
    w1 = 2 * math.pi * 1.105
    assert w1**2 == pytest.approx(quoted("active_control", "48.2"), abs=0.05)
    assert 48.2 + 40 * 0.657**2 == pytest.approx(quoted("active_control", "65.5"), abs=0.05)
    assert math.sqrt(65.5) / (2 * math.pi) == pytest.approx(quoted("active_control", "1.288"), abs=0.0005)
    assert 1.74 * 1.105 / 1.288 == pytest.approx(quoted("active_control", "1.49 %"), abs=0.005)
    pos = ac.oscillating_poles(ac.closed_loop(chain, ac.Controller(3, 3, 40.0, law=ac.POSITION))[0])[0]
    assert pos.freq_hz == pytest.approx(quoted("active_control", "1.280"), abs=0.0005)
    assert 100 * pos.zeta == pytest.approx(quoted("active_control", "1.52 %"), abs=0.005)
    # spillover: −0.167 → −0.117 by the estimate, −0.103 exactly; unstable from 6.0 by the estimate, 6.06 exactly
    spill = ac.Controller(0, 3, 20.0)
    assert ac.modal_damping_estimate(chain, spill)[1] == pytest.approx(-quoted("active_control", "0.167"), abs=0.0005)
    assert 0.05 - 0.167 == pytest.approx(-quoted("active_control", "0.117"))
    poles = np.linalg.eigvals(ac.closed_loop(chain, spill)[0])
    mode2 = poles[np.argmin(np.abs(np.abs(poles) - 20.0) + (poles.imag <= 0) * 1e9)]
    assert -mode2.real / abs(mode2) == pytest.approx(-quoted("active_control", "0.103"), abs=0.0005)
    assert 0.05 * 40 * 3 == pytest.approx(quoted("active_control", "6.0"))
    onset = brentq(lambda g: ac.max_real(ac.closed_loop(chain, ac.Controller(0, 3, g))[0]), 1.0, 15.0)
    assert onset == pytest.approx(quoted("active_control", "6.06"), abs=0.005)
    # its limit cycle at 5 N: N = 6.06/20 = 0.303, β 0.240, V 1.04 m/s, 52 mm at 20 rad/s (page 54 mm)
    assert 6.06 / 20 == pytest.approx(quoted("active_control", "0.303"), abs=0.0005)

    def describing(beta: float) -> float:
        return 2 / math.pi * (math.asin(beta) + beta * math.sqrt(1 - beta * beta))

    beta = brentq(lambda b: describing(b) - 0.303, 1e-6, 1 - 1e-9)
    assert beta == pytest.approx(quoted("active_control", "0.240"), abs=0.0005)
    assert 5 / (20 * 0.240) == pytest.approx(quoted("active_control", "1.04"), abs=0.005)
    assert 1000 * 1.04 / 20 == pytest.approx(52)
    # lag: 1/τ = 50 rad/s = 7.96 Hz
    assert 1 / 0.02 / (2 * math.pi) == pytest.approx(quoted("active_control", "7.96"), abs=0.005)
    # at k_v = 100 N·s/m with the lags: a pole at 8.621 Hz, ζ −0.63 %
    lagged = ac.oscillating_poles(ac.closed_loop(chain, ac.Controller(3, 3, 100.0, lag=0.02))[0])
    top = max(lagged, key=lambda p: p.freq_hz)
    assert top.freq_hz == pytest.approx(quoted("active_control", "8.621"), abs=0.0005)
    assert 100 * top.zeta == pytest.approx(-quoted("active_control", "0.63 %"), abs=0.005)
    # the TMD: 2.32 kg modal, 0.116 kg, 1.053 Hz, ζ 0.127
    assert 1 / 0.657**2 == pytest.approx(quoted("active_control", "2.32"), abs=0.005)
    mu = quoted("active_control", "5 %") / 100
    j, mt, kt, ct = ac.tmd_for(chain, 3, mu)
    assert (1 + mu, 3 * mu) == pytest.approx(
        (quoted("active_control", "1.05"), quoted("active_control", "0.15"))
    )  # Den Hartog's f ratio and 3μ
    assert w[0] / (2 * math.pi) == pytest.approx(quoted("active_control", "1.1055"), abs=5e-5)
    assert j == 3
    assert mt == pytest.approx(quoted("active_control", "0.116"), abs=0.0005)
    assert math.sqrt(kt / mt) / (2 * math.pi) == pytest.approx(quoted("active_control", "1.053"), abs=0.0005)
    assert 1.1055 / 1.05 == pytest.approx(quoted("active_control", "1.053"), abs=0.0005)
    assert ct / (2 * math.sqrt(kt * mt)) == pytest.approx(quoted("active_control", "0.127"), abs=0.0005)
    # it and velocity feedback at 2.3 N·s/m both cut the tip's peak from 0.257 to 0.051 m/N
    f = np.linspace(0.5, 2.0, 6001)
    _, B, Cx = ac.closed_loop(chain, None)
    open_peak = np.abs(ac.frf(ac.closed_loop(chain, None)[0], B, Cx, 3, 3, f)).max()
    assert open_peak == pytest.approx(quoted("active_control", "0.257"), abs=0.0005)
    A, B, Cx = ac.closed_loop(chain, None, (j, mt, kt, ct))
    assert np.abs(ac.frf(A, B, Cx, 3, 3, f)).max() == pytest.approx(quoted("active_control", "0.051"), abs=0.0005)
    A, B, Cx = ac.closed_loop(chain, ac.Controller(3, 3, quoted("active_control", "2.3")))
    assert np.abs(ac.frf(A, B, Cx, 3, 3, f)).max() == pytest.approx(0.051, abs=0.0005)
    # skyhook: peak 1.155, 0.0408 against the passive 0.0589 at 5 f_n
    sky_zeta, passive_zeta = quoted("active_control", "0.5"), quoted("active_control", "0.1")
    assert 1 - sky_zeta**2 == pytest.approx(quoted("active_control", "0.75"))
    assert 1 / (2 * 0.5 * math.sqrt(0.75)) == pytest.approx(quoted("active_control", "1.155"), abs=0.0005)
    r = np.linspace(0.01, 3, 30001)
    assert ac.skyhook(r, passive_zeta, sky_zeta)[1].max() == pytest.approx(
        quoted("active_control", "1.155"), abs=0.0005
    )
    passive, sky, _ = ac.skyhook(np.array([5.0]), passive_zeta, sky_zeta)
    assert sky[0] == pytest.approx(quoted("active_control", "0.0408"), abs=0.00005)
    assert passive[0] == pytest.approx(quoted("active_control", "0.0589"), abs=0.00005)
    # the page's machine keeps its damper beside the skyhook: peak 1.048, 0.0572 at 5 f_n; passive alone 5.12; a
    # passive ζ = 0.5 1.468 and 0.208
    assert 20 / (2 * math.sqrt(400 * 1)) == pytest.approx(0.5)
    _, _, both = ac.skyhook(r, passive_zeta, sky_zeta)
    assert both.max() == pytest.approx(quoted("active_control", "1.048"), abs=0.0005)
    assert ac.skyhook(np.array([5.0]), passive_zeta, sky_zeta)[2][0] == pytest.approx(
        quoted("active_control", "0.0572"), abs=0.00005
    )
    assert ac.skyhook(r, passive_zeta, 0.0)[0].max() == pytest.approx(quoted("active_control", "5.12"), abs=0.005)
    wide = ac.skyhook(r, 0.5, 0.0)[0]
    assert wide.max() == pytest.approx(quoted("active_control", "1.468"), abs=0.0005)
    assert ac.skyhook(np.array([5.0]), 0.5, 0.0)[0][0] == pytest.approx(quoted("active_control", "0.208"), abs=0.0005)
    # state feedback on 1 kg, 400 N/m, 2 N·s/m to 30 rad/s, ζ 0.7: k_p 500, k_v 40
    kp, kv = 1 * 30**2 - 400, 2 * 1 * 0.7 * 30 - 2
    assert (kp, kv) == pytest.approx((500, 40))
    lam = np.roots([1.0, 2 + kv, 400 + kp])
    assert np.abs(lam) == pytest.approx([30, 30])
    assert -lam[0].real / abs(lam[0]) == pytest.approx(quoted("active_control", "0.7"))
    # its observer at 100 rad/s, 0.7: l1 138, l2 9324
    l1, l2 = 140 - 2, 10_000 - 400 - 2 * 138
    assert (l1, l2) == (138, 9324)
    A = np.array([[0.0, 1.0], [-400.0, -2.0]])
    err = np.linalg.eigvals(A - np.outer([l1, l2], [1.0, 0.0]))
    assert np.abs(err) == pytest.approx([100, 100])
    assert -err[0].real / abs(err[0]) == pytest.approx(quoted("active_control", "0.7"))

    # positive position feedback: stable for γ < 1 (here on mode 2, ζ 0.05, the filter at its frequency, ζ_f 0.3)
    def ppf_max_real(gamma: float) -> float:
        wr, zr, wf, zf = 20.0, 0.05, 20.0, 0.3
        M = np.array(
            [
                [0, 1, 0, 0],
                [-(wr**2), -2 * zr * wr, gamma * wr**2, 0],
                [0, 0, 0, 1],
                [wf**2, 0, -(wf**2), -2 * zf * wf],
            ]
        )
        return float(np.linalg.eigvals(M).real.max())

    assert ppf_max_real(0.9) < 0 < ppf_max_real(1.1)
    # a shunt: 100 nF at 50 Hz needs 101 H
    assert 1 / ((2 * math.pi * 50) ** 2 * 1e-7) == pytest.approx(101, abs=0.5)
