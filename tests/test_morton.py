"""The Morton effect (`RotorSystem.morton`): the film at journal A bows the shaft, in the time response against
its linear loop (`rotor_modes.morton_loop`)."""

import cmath
import math

import pytest

from vib_tutorial.core.rotor import Morton, RotorSystem
from vib_tutorial.core.rotor_modes import morton_loop
from vib_tutorial.core.rotor_simulator import RPM, RotorSimulator


def _run(system: RotorSystem, rpm: float, until: float) -> RotorSimulator:
    sim = RotorSimulator(system)
    sim.target = rpm / RPM
    sim.accel = 1e5 / RPM  # at speed at once: the bow starts from the steady whirl
    while sim.t < until - 0.5 * sim.step_size():
        sim.advance(min(0.5, until - sim.t))
    return sim


def test_the_bow_settles_where_the_loop_says_below_its_onset():
    s = RotorSystem(morton=Morton())
    loop = morton_loop(s, [1000.0 / RPM])
    assert loop.stable[0]
    sim = _run(s, 1000.0, 8.0 / -loop.rate[0].real)  # settling as e^{Re(s) t}
    assert sim.film_bow == pytest.approx(complex(loop.bow[0]), rel=0.01)
    assert sim.thermal_bow == 0  # no rub


def test_past_its_onset_the_bow_spirals_out_against_the_spin_at_the_loops_rate():
    s = RotorSystem(morton=Morton())
    loop = morton_loop(s, [1450.0 / RPM])
    assert not loop.stable[0]
    rate, fixed = complex(loop.rate[0]), complex(loop.bow[0])
    sim = _run(s, 1450.0, 10.0)
    b0, t0 = sim.film_bow - fixed, sim.t
    sim = _run(s, 1450.0, 20.0)
    measured = cmath.log((sim.film_bow - fixed) / b0) / (sim.t - t0)
    assert measured.real == pytest.approx(rate.real, rel=0.05)  # growing
    assert measured.imag == pytest.approx(rate.imag, rel=0.05) and rate.imag < 0  # turning against the spin


def test_the_film_bow_loads_the_shaft_as_a_bow_and_resets():
    s = RotorSystem(morton=Morton())
    sim = RotorSimulator(s)
    sim.film_bow = 2e-5j
    bowed = s.with_(morton=None, bow=2e-5, bow_angle=0.5 * math.pi)
    assert sim.force(0.3, 100.0, 0.0) == pytest.approx(RotorSimulator(bowed).force(0.3, 100.0, 0.0))
    sim.reset()
    assert sim.film_bow == 0
    sim.film_bow = 1e-5
    sim.set_system(s.with_(morton=None))
    assert sim.film_bow == 0 and not sim.bowing
    with pytest.raises(ValueError):
        RotorSystem(morton=Morton(time_constant=0.0))
    with pytest.raises(ValueError):
        RotorSystem(morton=Morton(gain=-1.0))
