"""Band-limited random inputs stepped live (`core/noise.py`, #574 N12): the knots, the filters, the driven chain."""

import numpy as np
import pytest
import scipy.signal

from vib_tutorial.core.model import ChainSystem, state_space
from vib_tutorial.core.noise import BASE, Knots, butterworth, driven_chain, knot_psd


def test_knots_are_white_samples_linear_between():
    # one a step: the rng's draws in order, from 0 at the start; a new rms applies from the next step
    k = Knots(2, 3.0, np.random.default_rng(5))
    first = k.with_last(4)
    draws = np.random.default_rng(5).standard_normal((6, 2))
    assert np.array_equal(first[0], [0.0, 0.0]) and first[1:] == pytest.approx(3.0 * draws[:4])
    k.rms = 1.0
    assert k.next(1)[0] == pytest.approx(draws[4]) and k.last == pytest.approx(draws[4])
    # one every 4 steps: sample 0 drawn, the steps between linear, whatever the calls' lengths
    a, b = Knots(1, 1.0, np.random.default_rng(2), per=4), Knots(1, 1.0, np.random.default_rng(2), per=4)
    whole = a.next(12)[:, 0]
    parts = np.concatenate([b.next(n)[:, 0] for n in (3, 1, 5, 3)])
    assert whole == pytest.approx(parts)
    s = np.random.default_rng(2).standard_normal((4, 1))[:, 0]
    assert whole[3] == pytest.approx(s[1]) and whole[1] == pytest.approx(0.5 * (s[0] + s[1]))
    assert knot_psd(0.0, 2.0, 0.01) == pytest.approx(0.08) and knot_psd(100.0, 2.0, 0.01) == pytest.approx(0.0)


def test_the_filters_gain_is_scipys_butterworth():
    f = np.array([0.5, 2.0, 7.0, 30.0])
    band = butterworth(3, 10.0, 1.0)
    z, p, k = scipy.signal.butter(3, 2 * np.pi * 10.0, analog=True, output="zpk")
    zh, ph, kh = scipy.signal.butter(3, 2 * np.pi * 1.0, btype="highpass", analog=True, output="zpk")
    _, h = scipy.signal.freqs_zpk(np.r_[z, zh], np.r_[p, ph], k * kh, 2 * np.pi * f)
    assert band.order == 6 and band.gain(f) == pytest.approx(np.abs(h) ** 2, rel=1e-9)
    low = butterworth(2, 5.0)
    assert low.gain(0.0) == pytest.approx(1.0) and low.gain(5.0) == pytest.approx(0.5)
    with pytest.raises(ValueError, match="flat"):
        butterworth(0, 5.0)


def test_a_driven_chain_is_the_chain_with_its_inputs_wired_on():
    s = ChainSystem([1.0, 2.0, 0.5], [400.0, 300.0, 200.0], [1.0, 0.5, 0.2])
    A0, B0 = state_space(s)
    white = driven_chain(s, [0, 2], forces=[0])  # straight onto masses 1 and 3, and a machine on m1
    assert not white.base and np.array_equal(white.A, A0)
    assert white.B == pytest.approx(np.column_stack([B0[:, 0], B0[:, 2], B0[:, 0]]))
    assert white.stream_rows[1, 6 + 1] == 1.0  # stream 2's force is its knot
    low = butterworth(2, 5.0)
    shaken = driven_chain(s, [BASE], low)
    n = 3
    assert shaken.base and shaken.filters == 2 * n + 2 and shaken.A.shape == (10, 10)
    assert shaken.A[2 * n + 1, 8:] == pytest.approx(low.c) and shaken.A[2 * n, 2 * n + 1] == 1.0
    # the base still, mass 1 at x: its spring and damper pull it back as the fixed chain's do
    assert shaken.A[n, 2 * n] == pytest.approx(400.0) and shaken.A[:6, :6] == pytest.approx(A0)
    kept = driven_chain(s, [1], low, base=True)
    assert kept.base and kept.A[n + 1, 8:] == pytest.approx(low.c / 2.0)
