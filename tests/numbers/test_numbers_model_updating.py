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
    from vib_tutorial.course.updating_trials import OPENING

    factor = quoted("model_updating", "1.3")
    assert OPENING.changes == (("k", 2, factor),)  # the page's opening error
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


def test_model_updating_driven_at_mode_1():
    """The worked example's drive: both chains at the noisy test's mode 1, mode 1's term alone at m4, against the
    page's readout at the opening."""
    from vib_tutorial.course.updating_trials import OPENING
    from vib_tutorial.view_models import updating as v

    live = v.live(v.resolve(OPENING, ChainSystem.uniform(4)))
    assert live.freq == pytest.approx(quoted("model_updating", "1.1075"), abs=5e-5)
    W = 2 * math.pi * live.freq
    assert W == pytest.approx(quoted("model_updating", "6.959"), abs=5e-4)
    rows = []
    for system in (live.structure, live.model):
        mode = modal_analysis(system).modes[0]
        w, z, phi = mode.omega_n, mode.damped.zeta, mode.shape_mass_normalized
        re, im = w * w - W * W, 2 * z * w * W
        rows.append((w, 100 * z, phi[0], phi[3], re, im, math.hypot(re, im), math.degrees(math.atan2(im, re))))
        rows[-1] += (1000 * phi[0] * phi[3] / math.hypot(re, im),)
    assert rows[0] == pytest.approx(
        (
            quoted("model_updating", "6.946"),
            quoted("model_updating", "1.74 %"),
            0.2280,
            quoted("model_updating", "0.6565"),
            -quoted("model_updating", "0.176"),
            quoted("model_updating", "1.679"),
            quoted("model_updating", "1.688"),
            quoted("model_updating", "96.0"),
            quoted("model_updating", "88.7"),
        ),
        rel=3e-3,  # each to the digits quoted (1.74 % is 1.736)
    )
    assert rows[1] == pytest.approx(
        (
            quoted("model_updating", "7.096"),
            quoted("model_updating", "1.72 %"),
            quoted("model_updating", "0.2395"),
            quoted("model_updating", "0.6481"),
            quoted("model_updating", "1.925"),
            quoted("model_updating", "1.694"),
            quoted("model_updating", "2.564"),
            quoted("model_updating", "41.3"),
            quoted("model_updating", "60.5"),
        ),
        rel=3e-3,  # each to the digits quoted (1.74 % is 1.736)
    )
    assert rows[1][-1] / rows[0][-1] == pytest.approx(quoted("model_updating", "0.68"), abs=0.005)
    while live.t < 120.0:
        live.advance(10.0)
    text = v.readout(live)
    swing, lag = quoted("model_updating", "88.7"), quoted("model_updating", "96.4")
    share, model_lag = quoted("model_updating", "0.68"), quoted("model_updating", "41.8")
    assert f"the structure swings {swing} mm, {lag}° behind" in text
    assert f"the model 60 mm ({share} of it), {model_lag}° behind" in text


def test_model_updating_checking_the_updated_model():
    """Checking the updated model: the opening model fitted to the page's test on modes 1 to 3's frequencies, with
    three sets of springs, and mode 4 predicted."""
    from vib_tutorial.core import model_updating as mu

    chain = ChainSystem.uniform(4)
    start = mu.Errors(np.ones(4), np.array([1.0, 1.0, 1.3, 1.0]), np.ones(4))
    test = mu.measure(chain, mu.Source.EXACT, np.ones(4, bool), seed=1)
    assert round(test.modes[0].fn_hz, 4) == 1.1075  # the worked example's test
    fitted = [(0, 0), (1, 1), (2, 2)]
    what = mu.Residuals(shapes=False)

    def mode_4(errors: mu.Errors) -> float:
        """Mode 4's frequency error against the test, %."""
        f = modal_analysis(errors.model(chain)).modes[3].damped.fn_hz
        return 100 * (f / test.modes[3].fn_hz - 1)

    def fit(springs: list[int]) -> mu.Errors:
        params = [mu.Parameter(mu.Kind.SPRING, j) for j in springs]
        theta = np.zeros(len(params))
        for _ in range(20):
            step, biggest = mu.gauss_newton_step(chain, start, test, params, fitted, theta, what)
            theta = step.theta
            if biggest < 1e-10:
                break
        assert np.abs(mu.residual(chain, step.errors, test, fitted, what)).max() < (5e-3 if len(springs) == 1 else 1e-8)
        return step.errors

    assert round(mode_4(start), 1) == quoted("model_updating", "6.5 %")
    alone = fit([2])
    assert round(-mode_4(alone), 2) == quoted("model_updating", "0.35 %")
    assert round(alone.stiffness[2], 2) == quoted("model_updating", "0.99")
    every = fit([0, 1, 2, 3])
    assert round(mode_4(every), 1) == quoted("model_updating", "4.3 %")
    assert round(every.stiffness[2], 2) == quoted("model_updating", "1.16")
    wrong = fit([0, 1, 3])
    assert round(mode_4(wrong), 1) == quoted("model_updating", "7.8 %") and mode_4(wrong) > mode_4(start)
