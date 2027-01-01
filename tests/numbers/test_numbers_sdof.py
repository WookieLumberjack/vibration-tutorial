"""The numbers `theory/sdof.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


# --------------------------------------------------------------------- the One mass and Signals pages' trials
def test_single_oscillator_trials():
    import math

    from vib_tutorial.core.sdof import Oscillator, receptance

    osc = Oscillator()
    assert osc.natural_hz == pytest.approx(quoted("sdof", "3.18"), abs=0.005)
    assert osc.zeta == pytest.approx(quoted("sdof", "0.05"))
    assert math.exp(osc.log_decrement) == pytest.approx(quoted("sdof", "1.37"), abs=0.005)
    assert osc.log_decrement == pytest.approx(quoted("sdof", "0.315"), abs=0.0005)
    assert osc.time_constant == pytest.approx(1.0)
    slow = Oscillator(1, 400, 80).poles()
    assert sorted(slow.real) == pytest.approx([-74.6, -5.4], abs=0.05)
    two = Oscillator(1, 400, 80).poles().real.max()  # ζ = 2
    assert -two / osc.omega_n == pytest.approx(0.27, abs=0.005) and -1 / two == pytest.approx(0.19, abs=0.005)
    assert 1 / 20 == pytest.approx(quoted("sdof", "0.05"))  # critical: a double root at −ω_n
    static = 1e3 / osc.stiffness  # mm, for 1 N
    assert static == pytest.approx(quoted("sdof", "2.5")) and 2 * osc.zeta == pytest.approx(quoted("sdof", "0.1"))
    assert static / (2 * osc.zeta) == pytest.approx(25.0)  # mm at resonance, Q = 10
    lo, hi = osc.half_power_hz()
    assert (lo, hi) == pytest.approx((quoted("sdof", "3.01"), quoted("sdof", "3.33")), abs=0.005)
    beat = osc.natural_hz - 3.0
    assert beat == pytest.approx(0.18, abs=0.005) and 1 / beat == pytest.approx(5.5, abs=0.05)
    undamped = Oscillator(1, 400, 0)
    assert abs(receptance(undamped, np.array([3.0]))[0]) == pytest.approx(0.022, abs=0.0005)
    assert 1 / (2 * undamped.omega_n) == pytest.approx(0.025)  # F/2mω_n, m/s
    assert (1e-4 / 1) / (2 * 0.05) == pytest.approx(1e-3)
    assert 1 / (2 * osc.omega_n) == pytest.approx(0.025)  # the Nyquist circle's diameter 1/cω_n, m/N


def test_single_oscillator_worked_example_and_springs():
    """The figures Single oscillator's worked example and its springs quote, on the page's defaults."""
    from vib_tutorial.core.sdof import Oscillator, receptance

    osc = Oscillator()
    assert (osc.mass, osc.stiffness, osc.damping) == (1.0, 400.0, 2.0)
    assert osc.omega_n == pytest.approx(20.0) and osc.critical == pytest.approx(40.0)
    assert 100 * osc.zeta == pytest.approx(quoted("sdof", "5 %"))
    assert osc.omega_d == pytest.approx(quoted("sdof", "19.97"), abs=0.005)
    # 0.13 % below ω_n at ζ = 5 %, the most of the 0.5–5 % of most structures
    assert 100 * (1 - osc.omega_d / osc.omega_n) == pytest.approx(quoted("sdof", "0.13 %"), abs=0.005)
    assert osc.log_decrement == pytest.approx(quoted("sdof", "0.315"), abs=0.0005)
    omega = 2 * math.pi * 3.0
    r = omega / osc.omega_n
    assert omega == pytest.approx(quoted("sdof", "18.85"), abs=0.005)
    assert r == pytest.approx(quoted("sdof", "0.942"), abs=0.0005)
    assert 1 - r**2 == pytest.approx(quoted("sdof", "0.1117"), abs=0.00005)
    assert 2 * osc.zeta * r == pytest.approx(quoted("sdof", "0.0942"), abs=0.00005)
    assert math.hypot(1 - r**2, 2 * osc.zeta * r) == pytest.approx(0.1462, abs=0.00005)
    assert 2.5 / 0.1462 == pytest.approx(17.1, abs=0.05)  # mm, from the rounded numbers
    h = receptance(osc, np.array([3.0]))[0]
    assert abs(h) * 1e3 == pytest.approx(quoted("sdof", "17.1"), abs=0.05)  # mm, for 1 N
    assert abs(h) * osc.stiffness == pytest.approx(quoted("sdof", "6.84"), abs=0.005)
    assert -math.degrees(math.atan2(h.imag, h.real)) == pytest.approx(quoted("sdof", "40.1"), abs=0.05)
    assert math.degrees(math.atan2(0.0942, 0.1117)) == pytest.approx(
        quoted("sdof", "40.1"), abs=0.05
    )  # from the rounded numbers too
    assert 2 * osc.zeta * osc.natural_hz == pytest.approx(quoted("sdof", "0.32"), abs=0.005)
    # Two of its springs side by side, and end to end.
    assert Oscillator(1, 800, 0).natural_hz == pytest.approx(quoted("sdof", "4.50"), abs=0.005)
    assert Oscillator(1, 200, 0).natural_hz == pytest.approx(quoted("sdof", "2.25"), abs=0.005)


def test_damping_models_trials():
    from vib_tutorial.core.damping_models import Matched, Model, coulomb_stop

    m = Matched()
    wn = m.omega_n
    assert m.energy_per_cycle(Model.VISCOUS, np.array([wn]))[0] == pytest.approx(0.0126, abs=5e-5)
    assert m.friction == pytest.approx(0.31, abs=0.005)
    assert m.energy_per_cycle(Model.VISCOUS, np.array([2 * wn]))[0] == pytest.approx(0.0251, abs=5e-5)
    assert m.energy_per_cycle(Model.ZENER, np.array([2 * wn]))[0] == pytest.approx(0.0107, abs=5e-5)
    assert 4 * m.friction / np.pi == pytest.approx(quoted("sdof", "0.4"), abs=0.005)
    assert 4 * m.friction / m.stiffness == pytest.approx(0.0031, abs=5e-5)
    half_cycles, where = coulomb_stop(m.stiffness, m.friction, 0.01)
    assert half_cycles == 6 and abs(where) == pytest.approx(0.00058, abs=5e-6)
    k0, k1, _ = m.zener()
    assert (k0, k0 + k1) == pytest.approx((364, 444), abs=0.5)


def test_damping_models_worked_example():
    """The figures the Single oscillator's damping laws' worked example quotes, on the page's defaults, from the rounded numbers it
    shows too; and its equivalent viscous damping and loss factor formulas."""
    from vib_tutorial.core.damping_models import Matched, Model, coulomb_decay, coulomb_stop
    from vib_tutorial.core.sdof import Oscillator

    m = Matched()
    assert (m.mass, m.stiffness, m.relax) == (1.0, 400.0, 1.0)
    assert (m.zeta, m.amplitude) == (quoted("sdof", "0.05"), quoted("sdof", "0.01"))
    wn = m.omega_n
    assert wn == pytest.approx(20.0)
    assert m.natural_hz == pytest.approx(quoted("sdof", "3.18"), abs=0.005)
    assert m.c == pytest.approx(2.0)
    U = 0.5 * m.stiffness * m.amplitude**2
    assert U == pytest.approx(0.020) and m.eta == pytest.approx(quoted("sdof", "0.1"))
    w = np.array([wn])
    for model in Model:
        assert m.energy_per_cycle(model, w)[0] * 1e3 == pytest.approx(quoted("sdof", "12.57"), abs=0.005)
        assert m.energy_per_cycle(model, w)[0] * 1e3 == pytest.approx(
            quoted("sdof", "12.6"), abs=0.05
        )  # the loops' readout
        K = m.dynamic_stiffness(model, w)[0]
        assert m.energy_per_cycle(model, w)[0] / (2 * math.pi * 0.5 * K.real * m.amplitude**2) == pytest.approx(
            K.imag / K.real
        )  # η = W_d/2πU = K''/K'
    assert 2 * math.pi * 0.1 * 20 == pytest.approx(quoted("sdof", "12.57"), abs=0.005)  # mJ, from the rounded numbers
    assert math.pi * 2 * 20 * 0.01**2 * 1e3 == pytest.approx(quoted("sdof", "12.57"), abs=0.005)
    # friction
    assert m.friction == pytest.approx(quoted("sdof", "0.314"), abs=0.0005)
    assert 12.57 / 40 == pytest.approx(quoted("sdof", "0.314"), abs=0.0005)
    assert 1e3 * m.friction == pytest.approx(314, abs=0.5)  # the Damping box's readout, 314 mN
    assert 1e3 * m.zener()[2] == pytest.approx(quoted("sdof", "45.2"), abs=0.05)
    assert abs(coulomb_stop(m.stiffness, m.friction, m.amplitude)[1]) * 1e6 == pytest.approx(575, abs=0.5)
    assert 4 * m.friction / m.stiffness * 1e3 == pytest.approx(quoted("sdof", "3.14"), abs=0.005)
    assert m.friction / m.stiffness * 1e3 == pytest.approx(quoted("sdof", "0.785"), abs=0.0005)
    half_cycle = quoted("sdof", "1.57")
    assert 2 * m.friction / m.stiffness * 1e3 == pytest.approx(half_cycle, abs=0.005)
    turns = [10 - half_cycle * n for n in range(1, 7)]  # from the rounded 1.57 mm a half cycle
    assert turns == pytest.approx(
        [
            quoted("sdof", "8.43"),
            quoted("sdof", "6.86"),
            quoted("sdof", "5.29"),
            quoted("sdof", "3.72"),
            quoted("sdof", "2.15"),
            quoted("sdof", "0.58"),
        ],
        abs=0.005,
    )
    halves, stop = coulomb_stop(m.stiffness, m.friction, m.amplitude)
    assert halves == 6 and abs(stop) * 1e3 == pytest.approx(quoted("sdof", "0.58"), abs=0.005)
    t = np.linspace(0, 2.5 * 2 * math.pi / wn, 50001)  # its turns, every half period: 8.43, 6.86, … mm
    x = coulomb_decay(m.mass, m.stiffness, m.friction, m.amplitude, t)
    half = np.searchsorted(t, [n * math.pi / wn for n in range(1, 5)])
    assert np.abs(x[half]) * 1e3 == pytest.approx(
        [
            quoted("sdof", "8.43"),
            quoted("sdof", "6.86"),
            quoted("sdof", "5.29"),
            quoted("sdof", "3.72"),
        ],
        abs=0.005,
    )
    delta = Oscillator(1, 400, 2).log_decrement
    assert delta == pytest.approx(quoted("sdof", "0.315"), abs=0.0005)
    assert math.exp(-delta) == pytest.approx(quoted("sdof", "0.730"), abs=0.0005)
    assert math.exp(-0.315) == pytest.approx(quoted("sdof", "0.730"), abs=0.0005)
    # driven by 1 N
    assert abs(m.receptance(Model.HYSTERETIC, np.array([m.natural_hz]), 1.0)[0]) * 1e3 == pytest.approx(
        quoted("sdof", "25.0")
    )
    f = np.linspace(3.0, 3.3, 300001)
    assert np.abs(m.receptance(Model.VISCOUS, f, 1.0)).max() * 1e3 == pytest.approx(quoted("sdof", "25.03"), abs=0.005)
    assert 2.5 / (0.1 * math.sqrt(1 - 0.05**2)) == pytest.approx(quoted("sdof", "25.03"), abs=0.005)
    assert np.abs(m.receptance(Model.HYSTERETIC, f, 1.0)).max() == pytest.approx(0.025, rel=1e-6)
    assert 4 * m.friction / math.pi == pytest.approx(quoted("sdof", "0.4"))
    # the Zener element
    k0, k1, tau = m.zener()
    a = k1 / k0
    assert a == pytest.approx(quoted("sdof", "0.221"), abs=0.0005)
    assert a / (2 * math.sqrt(1 + a)) == pytest.approx(quoted("sdof", "0.1"))
    assert 1 + a == pytest.approx(quoted("sdof", "1.221"), abs=0.0005)
    assert 0.221 / (2 * math.sqrt(1.221)) == pytest.approx(
        quoted("sdof", "0.1"), abs=0.0005
    )  # η_max = k1/2√(k0(k0 + k1))
    assert k1 / (2 * math.sqrt(k0 * (k0 + k1))) == pytest.approx(quoted("sdof", "0.1"))
    assert k0 == pytest.approx(quoted("sdof", "363.8"), abs=0.05)
    assert k1 == pytest.approx(quoted("sdof", "80.4"), abs=0.05)
    assert 400 / (1 + 0.221 / 2.221) == pytest.approx(quoted("sdof", "363.8"), abs=0.05)
    assert tau * 1e3 == pytest.approx(quoted("sdof", "45.2"), abs=0.05)
    assert 1e3 / (20 * math.sqrt(1.221)) == pytest.approx(quoted("sdof", "45.2"), abs=0.05)
    assert m.loss_factor(Model.ZENER, w)[0] == pytest.approx(quoted("sdof", "0.1"))
    assert m.loss_factor(Model.ZENER, np.geomspace(0.1, 10, 2001) * wn).max() == pytest.approx(
        quoted("sdof", "0.1"), rel=1e-5
    )
    # equivalent viscous damping: velocity-squared drag a ẋ|ẋ| takes (8/3) a Ω² X³ a cycle
    drag, omega, X = 0.7, 13.0, 0.02
    th = np.linspace(0, 2 * math.pi, 400001)
    v = X * omega * np.cos(th)
    loss = np.trapezoid(drag * v * np.abs(v) * v, th / omega)  # ∮F dx = ∫F ẋ dt
    assert loss == pytest.approx(8 / 3 * drag * omega**2 * X**3, rel=1e-6)
    assert loss / (math.pi * omega * X**2) == pytest.approx(8 * drag * omega * X / (3 * math.pi), rel=1e-6)


def test_the_dwell_lands_when_two_estimates_agree_to_half_a_percent():
    from vib_tutorial.view_models.recorder import TOLERANCE

    assert TOLERANCE * 100 == quoted("sdof", "0.5 %")


def test_damping_layers():
    """Damping layers (#689 C-20): a part's loss weighted by its strain energy (Ungar and Kerwin), and Oberst's free
    layer on a bending bar."""
    steel, rubber = quoted("sdof", "0.001"), 1.0  # η's, beside it a pad a twentieth as stiff
    assert 1 + 1 / 20 == pytest.approx(quoted("sdof", "1.05")) and rubber / 20 == pytest.approx(quoted("sdof", "0.05"))
    assert (steel * 1 + rubber / 20) / (1 + 1 / 20) == pytest.approx(quoted("sdof", "0.049"), abs=0.0005)

    def free_layer(e1, h1, e2, h2, eta2):  # the layer's strain energy over the bar's, then its share of the loss
        ratio = (e2 * h2) / (e1 * h1) * (3 + 6 * h2 / h1 + 4 * (h2 / h1) ** 2)
        return eta2 * ratio / (1 + ratio)

    assert free_layer(200e9, 2e-3, 2e9, 2e-3, 1.0) == pytest.approx(quoted("sdof", "0.12"), abs=0.005)
    assert free_layer(200e9, 2e-3, 2e9, 4e-3, 1.0) == pytest.approx(quoted("sdof", "0.38"), abs=0.005)


def test_single_oscillator_response_map():
    """The s-plane figure (and its live widget, `vib-widgets`' ResponseMap, whose tests check the same): at
    ζ = 0.2 a circle of radius √2·ζω_n round the pole cuts s = iΩ ζω_n either side of ω_d, close to the exact
    half-power points, and the band is 2ζω_n to first order in ζ."""
    from vib_tutorial.core.sdof import Oscillator

    zeta = quoted("sdof", "0.2")
    o = Oscillator.from_modal(1.0, 1.0 / (2 * math.pi), zeta)  # ω_n = 1
    pole = o.poles()[np.argmax(o.poles().imag)]
    radius = math.sqrt(2) * zeta
    across = math.sqrt(radius**2 - pole.real**2)
    assert pole.real == pytest.approx(-zeta) and across == pytest.approx(zeta)
    lo, hi = (2 * math.pi * f for f in o.half_power_hz())
    assert (pole.imag - across, pole.imag + across) == pytest.approx((lo, hi), abs=1.4 * zeta**2)
    for small in (0.01, 0.05):
        lo, hi = (2 * math.pi * f for f in Oscillator.from_modal(1.0, 1.0 / (2 * math.pi), small).half_power_hz())
        assert (hi - lo) / (2 * small) == pytest.approx(1, abs=2 * small**2)
