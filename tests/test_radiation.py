"""Radiation from a baffled panel: Wallace's integral and its limits, the band averages against Maidanik, the
point-driven panel's energy balance, and the transmission loss's mass law and coincidence dip."""

import math

import numpy as np
import pytest

from vib_tutorial.core.beams_plates import Material, Plate
from vib_tutorial.core.radiation import (
    AIR,
    _factor,
    bending_wavenumber,
    critical_frequency,
    low_frequency_efficiency,
    mass_law,
    modal_efficiency,
    transmission_loss,
)

PLATE = Plate()  # 600 × 400 × 3 mm steel


def test_bending_wave_meets_sound_at_the_critical_frequency():
    fc = critical_frequency(PLATE)
    assert float(bending_wavenumber(PLATE, fc)) == pytest.approx(2 * math.pi * fc / AIR.c)
    assert critical_frequency(Plate(thickness=0.006)) == pytest.approx(fc / 2)  # ∝ 1/h


def test_wallace_low_frequency_limit():
    for m, n in ((1, 1), (3, 1), (1, 3)):
        sigma = modal_efficiency(PLATE, np.array([m]), np.array([n]), 5.0)[0, 0]
        assert sigma == pytest.approx(float(low_frequency_efficiency(PLATE, m, n, 5.0)), rel=2e-3)


def test_even_indices_cancel_to_higher_powers_of_k():
    """σ ∝ k² for odd–odd, k⁴ with one even index, k⁶ with two."""
    f = np.array([2.0, 4.0])
    for (m, n), power in (((1, 1), 2), ((2, 1), 4), ((1, 2), 4), ((2, 2), 6)):
        s = [modal_efficiency(PLATE, np.array([m]), np.array([n]), fi)[0, 0] for fi in f]
        assert math.log2(s[1] / s[0]) == pytest.approx(power, abs=0.02)


def test_well_above_coincidence_every_mode_radiates_fully():
    sigma = modal_efficiency(PLATE, np.arange(1, 4), np.arange(1, 3), 20e3)
    assert sigma == pytest.approx(np.ones_like(sigma), abs=0.01)


def test_the_integrand_is_continuous_through_its_removable_poles():
    for m in (1, 2, 3, 4):
        alpha = m * math.pi + np.array([-1e-6, 0.0, 1e-6])
        values = _factor(alpha, np.array([m]))[0]
        assert values == pytest.approx(np.full(3, values[1]), rel=1e-5)


def test_mass_law():
    lo = transmission_loss(PLATE, 0.01, np.array([250.0, 500.0]))
    assert lo[1] - lo[0] == pytest.approx(6.0, abs=0.2)  # 6 dB an octave
    heavy = transmission_loss(Plate(material=Material(rho=2 * 7850.0)), 0.01, 250.0)[0]
    assert heavy - lo[0] == pytest.approx(6.0, abs=0.2)  # and per doubling of mass
    assert float(mass_law(PLATE, 500.0)) - lo[1] == pytest.approx(5.2, abs=0.3)  # field incidence: ~5 dB less


def test_damping_fills_coincidence_in():
    """Above f_c the diffuse field's TL rises with the damping, about 10 log of the ratio."""
    fc = critical_frequency(PLATE)
    above = transmission_loss(PLATE, 0.01, 3 * fc)[0]
    damped = transmission_loss(PLATE, 0.1, 3 * fc)[0]
    assert damped - above == pytest.approx(10.0, abs=1.0)
