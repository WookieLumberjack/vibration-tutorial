"""core.foh's FohSteps against stepping the FOH update directly: several inputs, across calls, diagonalized
and not (a free chain: its rigid-body λ = 0 is defective, so Φ's eigenvectors are near parallel, cond ~10⁶
and up)."""

import numpy as np
import pytest

from vib_tutorial.core.foh import FohSteps, MapCache, foh_discretize, free, respond, transition, with_harmonic
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.simulator import state_space

CHAIN = ChainSystem([1.0, 2.0, 1.5], [400.0, 300.0, 500.0], [2.0, 1.0, 3.0])
FREE = ChainSystem([1.0] * 3, [0.0, 400.0, 400.0], [0.0, 2.0, 2.0])


@pytest.mark.parametrize(
    "system, h, modal",
    [(CHAIN, 1 / 160, True), (CHAIN, 1 / 2000, True), (FREE, 1 / 100, False), (FREE, 1 / 2000, False)],
)
def test_steps_match_the_update(system, h, modal):
    A, B = state_space(system)
    B = B[:, [0, 2]]
    f = np.random.default_rng(0).standard_normal((3000, 2))
    steps = FohSteps(A, B, h)
    assert steps.modal is modal
    z = np.vstack([steps.run(f[:1100]), steps.run(f[1100:1101]), steps.run(f[1101:])])  # carried across calls
    Phi, G0, G1 = foh_discretize(A, B, h)
    zk, f0, ref = np.zeros(A.shape[0]), np.zeros(2), []
    for f1 in f:
        zk = Phi @ zk + G0 @ f0 + G1 @ f1
        ref.append(zk)
        f0 = f1
    np.testing.assert_allclose(z, ref, atol=1e-10 * np.abs(ref).max())
    np.testing.assert_allclose(steps.state, ref[-1], atol=1e-10 * np.abs(ref).max())


@pytest.mark.parametrize("h", [1 / 160, 1 / 2000])
def test_a_state_set_is_where_it_carries_on(h):
    A, B = state_space(FREE)
    steps = FohSteps(A, B[:, :1], h)
    start = np.array([0.01, -0.02, 0.005, 0.0, 0.1, 0.0])
    steps.state = start
    np.testing.assert_allclose(steps.state, start, atol=1e-15)
    Phi, _, _ = foh_discretize(A, B[:, :1], h)
    np.testing.assert_allclose(steps.run(np.zeros(1))[0], Phi @ start, atol=1e-12)


def test_respond_and_free_step_the_update():
    # respond's states from a set state, two inputs, against stepping Φ, Γ₀, Γ₁; free's against powers of expm(A h).
    A, B = state_space(CHAIN)
    B = B[:, [0, 2]]
    h = 1 / 300
    f = np.random.default_rng(2).standard_normal((400, 2))
    z0 = np.array([0.01, -0.02, 0.005, 0.0, 0.1, 0.0])
    Phi, G0, G1 = foh_discretize(A, B, h)
    ref = [z0]
    for k in range(1, len(f)):
        ref.append(Phi @ ref[-1] + G0 @ f[k - 1] + G1 @ f[k])
    np.testing.assert_allclose(respond(A, B, h, f, z0), ref, rtol=0, atol=1e-12 * np.abs(ref).max())
    zf = free(A, h, 50, z0)
    np.testing.assert_allclose(zf[-1], np.linalg.matrix_power(Phi, 50) @ z0, rtol=0, atol=1e-12)
    assert zf.shape == (51, 6)


def test_a_sine_drive_as_two_states_is_stepped_exactly():
    # z' = A z + b sin Ωt from rest, stepped as w = (z, s, c) from (0, 1), is the FOH response to the sampled sine
    # (its error the FOH's on a sine: small at 200 samples a period).
    A, B = state_space(ChainSystem([1.0, 2.0], [400.0, 300.0], [2.0, 1.0]))
    b, omega, h = B[:, 1], 9.0, 2 * np.pi / 9.0 / 200
    w = free(with_harmonic(A, b, omega), h, 400, np.r_[np.zeros(4), 0.0, 1.0])
    t = np.arange(401) * h
    np.testing.assert_allclose(w[:, 4:], np.column_stack([np.sin(omega * t), np.cos(omega * t)]), atol=1e-12)
    z = respond(A, b[:, None], h, np.sin(omega * t))
    np.testing.assert_allclose(w[:, :4], z, atol=1e-4 * np.abs(z).max())


def test_a_map_cache_makes_each_map_once_and_starts_again_when_full():
    made = []
    cache: MapCache[float] = MapCache(size=2)

    def make(h):
        return lambda: made.append(h) or h

    assert [cache.get(h, make(h)) for h in (1.0, 1.0, 2.0)] == [1.0, 1.0, 2.0] and made == [1.0, 2.0]
    cache.get(3.0, make(3.0))  # full: forgets 1 and 2
    cache.get(1.0, make(1.0))
    assert made == [1.0, 2.0, 3.0, 1.0]
    A = np.array([[0.0, 1.0], [-4.0, 0.0]])
    z0 = np.array([0.3, -1.0])
    np.testing.assert_allclose(transition(A, 0.1) @ z0, free(A, 0.1, 1, z0)[1])  # e^{Ah}: free's one step
