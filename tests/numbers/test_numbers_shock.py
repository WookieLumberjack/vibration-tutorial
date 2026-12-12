"""The numbers `theory/shock.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_shock_worked_example():
    """The Theory's worked example: the default 10 g, 100 ms half-sine at Q = 10, its velocity change, the
    spectrum's impulse end, its peak and its stiff end, and the softest oscillator's stretch."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.shock import G, Pulse, Shape
    from vib_tutorial.course.shock_trials import OPENING, _peak_srs
    from vib_tutorial.view_models.shock import resolve

    t = resolve(OPENING, ChainSystem.uniform(4))
    assert (t.shape, t.peak, t.duration, t.q) == (Shape.HALF_SINE, 10.0, 100.0, 10.0)
    A, T = 10 * G, t.duration / 1e3
    assert T == quoted("shock", "0.1")
    assert A == pytest.approx(quoted("shock", "98.1"), abs=0.05)
    dv = 2 * A * T / math.pi
    assert dv == pytest.approx(quoted("shock", "6.24"), abs=0.005)
    p = Pulse()
    low, top = quoted("shock", "0.2"), quoted("shock", "8.25")
    assert low * T == pytest.approx(quoted("shock", "0.02")) and top * T == pytest.approx(quoted("shock", "0.825"))
    srs = _peak_srs(p, np.array([low, top, 500.0]))
    f = np.linspace(7.5, 9.0, 151)
    assert f[np.argmax(_peak_srs(p, f))] == pytest.approx(top, abs=0.05)  # the spectrum's peak
    assert 2 * math.pi * 0.2 * 6.24 == pytest.approx(quoted("shock", "7.84"), abs=0.005)
    assert 7.84 / G == pytest.approx(quoted("shock", "0.80"), abs=0.005)
    assert srs[0] == pytest.approx(quoted("shock", "0.74"), abs=0.005)
    assert srs[1] == pytest.approx(quoted("shock", "16.5"), abs=0.05)
    assert srs[1] / 10 == pytest.approx(quoted("shock", "1.65"), abs=0.005)
    assert srs[2] == pytest.approx(quoted("shock", "10.0"), abs=0.05)
    assert 6.24 / (2 * math.pi * 0.2) == pytest.approx(quoted("shock", "4.97"), abs=0.005)
    assert srs[0] * G / (2 * math.pi * low) ** 2 == pytest.approx(
        quoted("shock", "4.6"), abs=0.05
    )  # the damped stretch
