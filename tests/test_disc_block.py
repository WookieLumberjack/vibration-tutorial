"""`core/disc_block.py` (#478 Phase 4, Deriving the equations): the disc rolling on the sliding block.

Its matrices against T, V and D by finite differences, the frequencies the same in both coordinates, the
frictionless stepper against the closed form, the Coulomb limit, sticking while the disc swings, the contact force
against the disc's own free-body diagram, and the energy closing through stick–slip."""

from __future__ import annotations

import math

import numpy as np
import pytest
import scipy.linalg

from vib_tutorial.core.disc_block import (
    Coordinates,
    DiscBlock,
    Shape,
    Steps,
    accelerations,
    contact,
    pull,
    transform,
)
from vib_tutorial.core.stepping import Stepper

FRICTIONLESS = DiscBlock(friction=0.0)


def hessian(f, n: int = 2, h: float = 1e-4) -> np.ndarray:
    """The Hessian of f(q) at 0 by central differences (exact for a quadratic)."""
    H = np.empty((n, n))
    for i in range(n):
        for j in range(n):
            e_i, e_j = np.eye(n)[i] * h, np.eye(n)[j] * h
            H[i, j] = (f(e_i + e_j) - f(e_i - e_j) - f(-e_i + e_j) + f(-e_i - e_j)) / (4 * h * h)
    return H


@pytest.mark.parametrize("shape", list(Shape))
@pytest.mark.parametrize("coordinates", list(Coordinates))
def test_the_matrices_are_t_v_and_ds_hessians(shape, coordinates):
    p = DiscBlock(shape=shape)
    T = transform(coordinates)
    r = p.radius

    def kinetic(qd):  # from the bodies' own speeds: the block's, the disc's centre's, and its spin θ' = s'/r
        v, w = T @ qd
        return 0.5 * p.block * v * v + 0.5 * p.disc * (v + w) ** 2 + 0.5 * p.inertia * (w / r) ** 2

    def potential(q):
        x, s = T @ q
        return 0.5 * p.k1 * x * x + 0.5 * p.k2 * s * s

    def dissipation(qd):
        v, w = T @ qd
        return 0.5 * p.c1 * v * v + 0.5 * p.c2 * w * w

    M, C, K = p.matrices(coordinates)
    assert np.allclose(M, hessian(kinetic), rtol=1e-6)
    assert np.allclose(K, hessian(potential), rtol=1e-6)
    assert np.allclose(C, hessian(dissipation), rtol=1e-6)


def test_the_coupling_belongs_to_the_coordinates_and_the_frequencies_dont():
    p = DiscBlock()
    M, _, K = p.matrices(Coordinates.RELATIVE)
    assert M[0, 1] == p.disc and K[0, 1] == 0  # the travel on the block: coupled by the inertia only
    Ma, _, Ka = p.matrices(Coordinates.ABSOLUTE)
    assert Ma[0, 1] == pytest.approx(-p.spin) and Ka[0, 1] == pytest.approx(-p.k2)  # from the walls: both
    f_rel = np.sqrt(scipy.linalg.eigh(K, M, eigvals_only=True)) / (2 * math.pi)
    f_abs = np.sqrt(scipy.linalg.eigh(Ka, Ma, eigvals_only=True)) / (2 * math.pi)
    assert np.allclose(f_rel, f_abs) and np.allclose(f_rel, p.frequencies())
    slider = DiscBlock(shape=Shape.SLIDER)
    assert slider.matrices(Coordinates.ABSOLUTE)[0][0, 1] == 0  # no spin: from the walls M is diagonal


def test_the_discs_size_never_enters_the_motion():
    small, big = DiscBlock(radius=0.05), DiscBlock(radius=0.3)
    assert np.allclose(small.matrices()[0], big.matrices()[0]) and small.inertia != big.inertia
    assert (
        DiscBlock(shape=Shape.RING).frequencies()[0]
        < DiscBlock().frequencies()[0]
        < DiscBlock(shape=Shape.SLIDER).frequencies()[0]
    )  # the more spin, the slower


def test_frictionless_it_steps_the_closed_form():
    p = FRICTIONLESS
    z0 = np.array([0.02, -0.01, 0.0, 0.05])
    steps = Steps(p, z0)
    assert isinstance(steps, Stepper)
    ts, zs, forces, lost, heat = steps.advance(1.5)
    M, C, K = p.matrices()
    Minv = np.linalg.inv(M)
    A = np.block([[np.zeros((2, 2)), np.eye(2)], [-Minv @ K, -Minv @ C]])
    ref = np.array([scipy.linalg.expm(A * t) @ z0 for t in ts])
    assert np.max(np.abs(zs - ref)) < 1e-12 and not forces.any() and not heat.any()
    assert p.stored(z0) - p.stored(zs[-1]) == pytest.approx(lost[-1], rel=1e-9)


def coulomb(x0: float, F: float, k: float, mass: float, t: np.ndarray) -> np.ndarray:
    """The Coulomb oscillator from rest at x0: half swings about ±F/k, each 2F/k smaller, until it stops."""
    w = math.sqrt(k / mass)
    half = math.pi / w
    x = np.empty_like(t)
    a, t0 = x0, 0.0
    for i, ti in enumerate(t):
        while abs(a) > F / k and ti >= t0 + half:
            c = math.copysign(F / k, a)
            a, t0 = 2 * c - a, t0 + half
        if abs(a) <= F / k:
            x[i] = a
            continue
        c = math.copysign(F / k, a)
        x[i] = c + (a - c) * math.cos(w * (ti - t0))
    return x


def test_with_a_light_disc_it_is_the_coulomb_oscillator():
    """The block alone with friction: each half swing 2F/k₁ smaller, at √(k₁/M) between, stopped within F/k₁."""
    p = DiscBlock(disc=1e-9, k2=1e-6, c1=0.0, c2=0.0, friction=0.05)
    steps = Steps(p, np.array([0.05, 0.0, 0.0, 0.0]))
    ts, zs, _, _, _ = steps.advance(3.0)
    F, k = p.sliding, p.k1
    ref = coulomb(0.05, F, k, p.block + p.disc, ts)
    assert np.max(np.abs(zs[:, 0] - ref)) < 1e-8
    assert steps.stuck and abs(zs[-1, 0]) <= F / k


def test_stuck_the_block_stays_put_while_the_disc_swings_and_breaks_free_past_mu_n():
    p = DiscBlock(friction=0.2, c2=0.0)
    steps = Steps(p, np.array([0.0, 0.03, 0.0, 0.0]))  # the disc pulled along a still block
    assert steps.stuck  # the axle spring's 6 N less the disc's ... against μN = 5.9 N
    ts, zs, forces, _, _ = steps.advance(2.0)
    assert np.all(zs[:, 0] == 0.0) and np.all(zs[:, 2] == 0.0)
    assert np.max(np.abs(forces)) <= p.sliding * (1 + 1e-9)
    f_disc = math.sqrt(p.k2 / (p.disc + p.spin)) / (2 * math.pi)  # on the held block, alone
    s = zs[:, 1]
    crossings = np.flatnonzero(np.diff(np.sign(s)) > 0)
    assert (len(crossings) - 1) / (ts[crossings[-1]] - ts[crossings[0]]) == pytest.approx(f_disc, rel=2e-3)
    loose = Steps(DiscBlock(friction=0.05, c2=0.0), np.array([0.0, 0.03, 0.0, 0.0]))
    assert not loose.stuck and loose.way == 1.0  # the axle spring pulls the post along +x


def test_the_floor_holds_with_what_the_disc_and_the_wall_ask():
    p = DiscBlock(friction=0.5)
    z = np.array([0.004, 0.01, 0.0, 0.2])
    _, s_ddot = accelerations(p, z, 0.0, True)
    # The block's own free-body diagram, still: the wall's spring, the axle's spring and damper on the post, the
    # disc's push back along the top (−F_c), and the floor
    floor = p.k1 * z[0] - p.k2 * z[1] - p.c2 * z[3] + contact(p, s_ddot)
    assert pull(p, z) == pytest.approx(floor)


@pytest.mark.parametrize("stuck", [False, True])
def test_the_contact_force_is_the_discs_own_free_body_diagram(stuck):
    p = DiscBlock()
    z = np.array([0.01, -0.02, 0.1, 0.3])
    force = 0.0 if stuck else -p.sliding
    x_ddot, s_ddot = accelerations(p, z, force, stuck)
    if stuck:
        x_ddot = 0.0
    fc = contact(p, s_ddot)
    # translation: m(ẍ + s̈) = F_c − k₂s − c₂ṡ; spin: I θ'' = −F_c r
    assert p.disc * (x_ddot + s_ddot) == pytest.approx(fc - p.k2 * z[1] - p.c2 * z[3])
    assert p.inertia * s_ddot / p.radius == pytest.approx(-fc * p.radius)


@pytest.mark.parametrize("shape", list(Shape))
def test_the_energy_closes_through_stick_and_slip(shape):
    p = DiscBlock(shape=shape, friction=0.03)
    z0 = np.array([0.03, -0.02, 0.0, 0.0])
    steps = Steps(p, z0)
    stuck_seen = slid = False
    for _ in range(480):
        _, zs, _, lost, heat = steps.advance(1 / 60)
        stuck_seen |= steps.stuck
        slid |= not steps.stuck
    assert stuck_seen and slid
    assert heat[-1] > 0 and lost[-1] > 0
    assert p.stored(z0) - p.stored(zs[-1]) == pytest.approx(lost[-1] + heat[-1], rel=1e-9, abs=1e-14)
