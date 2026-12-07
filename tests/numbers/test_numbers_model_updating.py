"""The numbers `theory/model_updating.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core import (
    ChainSystem,
    modal_analysis,
)


def test_model_updating_worked_example():
    from vib_tutorial.core.model_updating import Kind, Parameter, frequency_sensitivity

    chain = ChainSystem.uniform(4)
    exact = modal_analysis(chain)
    stiff = chain.stiffness.copy()
    from vib_tutorial.gui.model_updating import TRIALS as UPDATING

    factor = quoted("model_updating", "1.3")
    assert UPDATING[0].changes == (("k", 2, factor),)  # the first trial, the page's opening error
    assert 100 * (factor - 1) == pytest.approx(quoted("model_updating", "30 %"))
    stiff[2] *= factor
    model = modal_analysis(ChainSystem(chain.masses, stiff, chain.damping))
    f0 = np.array([m.fn_hz for m in exact.modes])
    f1 = np.array([m.fn_hz for m in model.modes])
    assert f1 == pytest.approx(
        [
            quoted("model_updating", "1.129"),
            quoted("model_updating", "3.312"),
            quoted("model_updating", "4.906"),
            quoted("model_updating", "6.379"),
        ],
        abs=5e-4,
    )
    assert 100 * (f1 / f0 - 1) == pytest.approx(
        [
            quoted("model_updating", "2.2"),
            quoted("model_updating", "4.1"),
            quoted("model_updating", "0.6"),
            quoted("model_updating", "6.6"),
        ],
        abs=0.05,
    )
    assert 100 * (f1[3] / f0[3] - 1) == pytest.approx(quoted("model_updating", "6.6 %"), abs=0.05)
    assert [m.fn_hz for m in exact.modes] == pytest.approx(
        [
            quoted("model_updating", "1.105"),
            quoted("model_updating", "3.183"),
            quoted("model_updating", "4.877"),
            quoted("model_updating", "5.982"),
        ],
        abs=5e-4,
    )
    macs = [
        float((a.shape @ b.shape) ** 2 / ((a.shape @ a.shape) * (b.shape @ b.shape)))
        for a, b in zip(exact.modes, model.modes)
    ]
    assert macs == pytest.approx(
        [
            quoted("model_updating", "0.999"),
            quoted("model_updating", "0.993"),
            quoted("model_updating", "0.992"),
            quoted("model_updating", "0.988"),
        ],
        abs=5e-4,
    )
    springs = frequency_sensitivity(chain, exact, [Parameter(Kind.SPRING, j) for j in range(4)])
    masses = frequency_sensitivity(chain, exact, [Parameter(Kind.MASS, j) for j in range(4)])
    phi = exact.modes[0].shape_mass_normalized
    assert (exact.modes[0].omega_n, *phi) == pytest.approx(
        (
            quoted("model_updating", "6.946"),
            quoted("model_updating", "0.2280"),
            quoted("model_updating", "0.4285"),
            quoted("model_updating", "0.5774"),
            quoted("model_updating", "0.6565"),
        ),
        abs=1e-4,
    )
    assert 0.5774 - 0.4285 == pytest.approx(quoted("model_updating", "0.149"), abs=5e-4)
    assert 400 * 0.149**2 / (2 * 6.946**2) == pytest.approx(quoted("model_updating", "0.092"), abs=5e-4)
    assert springs == pytest.approx(
        np.array(
            [
                [
                    quoted("model_updating", "0.216"),
                    quoted("model_updating", "0.167"),
                    quoted("model_updating", "0.092"),
                    quoted("model_updating", "0.026"),
                ],
                [
                    quoted("model_updating", "0.167"),
                    0,
                    quoted("model_updating", "0.167"),
                    quoted("model_updating", "0.167"),
                ],
                [
                    quoted("model_updating", "0.092"),
                    quoted("model_updating", "0.167"),
                    quoted("model_updating", "0.026"),
                    quoted("model_updating", "0.216"),
                ],
                [
                    quoted("model_updating", "0.026"),
                    quoted("model_updating", "0.167"),
                    quoted("model_updating", "0.216"),
                    quoted("model_updating", "0.092"),
                ],
            ]
        ).T.T,
        abs=5e-4,
    )
    assert min(macs) > quoted("model_updating", "0.98")  # every pair above 0.98
    assert min(macs) == pytest.approx(quoted("model_updating", "0.99"), abs=0.005)  # one spring 30 % off: near 0.99
    scaled = ChainSystem(chain.masses * 1.1, chain.stiffness * 1.1, chain.damping)
    assert quoted("model_updating", "1.1") == 1.1  # every mass and spring by 1.1: no frequency moves
    assert [m.fn_hz for m in modal_analysis(scaled).modes] == pytest.approx(f0)
    assert min(macs) > quoted("model_updating", "0.9")  # a good correlation
    assert np.sum(springs, axis=1) == pytest.approx(quoted("model_updating", "0.5"))
    assert np.sum(masses, axis=1) == pytest.approx(-quoted("model_updating", "0.5"))
    share = 2 * springs[:, 2]
    assert 100 * share == pytest.approx([18, 33, 5, 43], abs=0.5)
    linear = 100 * (1.3 ** springs[:, 2] - 1)
    assert linear == pytest.approx(
        [
            quoted("model_updating", "2.4"),
            quoted("model_updating", "4.5"),
            quoted("model_updating", "0.7"),
            quoted("model_updating", "5.8 %"),
        ],
        abs=0.05,
    )
    y = np.log(f1 / f0)
    s = springs[:, 2]
    assert (float(s @ y), float(s @ s)) == pytest.approx((0.0226, 0.0833), abs=5e-5)
    theta = float(s @ y) / float(s @ s)
    assert (theta, math.exp(theta), 0.0226 / 0.0833) == pytest.approx(
        (quoted("model_updating", "0.271"), quoted("model_updating", "1.31"), quoted("model_updating", "0.271")),
        abs=5e-3,
    )
    scaled = modal_analysis(ChainSystem(1.1 * chain.masses, 1.1 * chain.stiffness, chain.damping))
    assert [m.fn_hz for m in scaled.modes] == pytest.approx(list(f0))
