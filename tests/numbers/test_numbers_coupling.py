"""The numbers `theory/coupling_notes.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from helpers import preset
from notes_quoting import quoted

from vib_tutorial.core import (
    ChainSystem,
    compare_coupled,
    coupled_model,
    modal_analysis,
)


def coupling_errors(system, split, mode_a=0, mode_b=0, a_mass="tip"):
    m = coupled_model(system, split, mode_a, mode_b, a_mass)
    return m, [(c.error, c.mac) for c in compare_coupled(m, modal_analysis(system))]


def test_modal_coupling_try_it():
    _, errs = coupling_errors(preset("absorber (undamped)").system, 1)
    assert all(abs(e) < 1e-9 for e, _ in errs)
    tuned = ChainSystem([1, 1, 0.1, 0.1], [400, 400, 40, 40], [2, 2, 0.2, 0.2])
    m, errs = coupling_errors(tuned, 2)
    assert m.mass_ratio == pytest.approx(0.14, abs=0.005)
    assert [e for e, _ in errs] == pytest.approx(
        [quoted("coupling_notes", "0.2 %") / 100, 0.0033], abs=0.0005
    )  # "about 0.2%"
    _, errs = coupling_errors(tuned, 2, a_mass="effective")
    assert max(abs(e) for e, _ in errs) == pytest.approx(
        quoted("coupling_notes", "3 %") / 100, abs=0.002
    )  # "about 3%", either sign
    _, errs = coupling_errors(ChainSystem.uniform(8), 6, mode_a=1)
    assert errs[0][0] == pytest.approx(-0.14, abs=0.005)  # "14% too low"


def test_modal_coupling_worked_example():
    import math

    from vib_tutorial.core.modal_coupling import subsystems

    chain = ChainSystem.uniform(4)
    A, B = subsystems(chain, 2)
    assert A.fn_hz[0] == pytest.approx(quoted("coupling_notes", "1.967"), abs=5e-4)
    assert B.fn_hz[0] == pytest.approx(quoted("coupling_notes", "1.967"), abs=5e-4)
    assert abs(A.Phi[:, 0]) == pytest.approx(
        [quoted("coupling_notes", "0.526"), quoted("coupling_notes", "0.851")], abs=5e-4
    )
    w2 = (2 * math.pi * 1.967) ** 2
    m_b_gamma2 = coupled_model(chain, 2).osc_b.m
    assert m_b_gamma2 == pytest.approx(quoted("coupling_notes", "1.89"), abs=0.005)  # Γ₂, well above 1/φ_tip² = 1.38
    assert (1 / 0.851**2, 1.38 * w2, 0.526 + 0.851, 1.89 * w2) == pytest.approx(
        (quoted("coupling_notes", "1.38"), 211, quoted("coupling_notes", "1.376"), 289), rel=3e-3
    )
    m = coupled_model(chain, 2)
    assert (m.osc_a.m, m.osc_b.m, m.m_a) == pytest.approx(
        (quoted("coupling_notes", "1.382"), quoted("coupling_notes", "1.894"), 1.488), abs=5e-4
    )
    assert m.m_a == pytest.approx(quoted("coupling_notes", "1.49"), abs=0.005)  # the residual mass on A
    assert (m.osc_a.k, m.osc_b.k) == pytest.approx((211, 289), abs=0.5)
    assert 2 - m.osc_b.m == pytest.approx(quoted("coupling_notes", "0.106"), abs=5e-4)
    mu = 1.894 / 1.382
    assert mu == pytest.approx(quoted("coupling_notes", "1.37"), abs=0.005)
    roots = (1 + mu / 2 - math.sqrt(mu + mu * mu / 4), 1 + mu / 2 + math.sqrt(mu + mu * mu / 4))
    assert (1 + mu / 2, math.sqrt(mu + mu * mu / 4)) == pytest.approx((1.685, 1.356), abs=5e-4)
    assert roots == pytest.approx((quoted("coupling_notes", "0.329"), quoted("coupling_notes", "3.04")), abs=0.005)
    f = (1.967 * math.sqrt(0.329), 1.967 * math.sqrt(3.04))
    assert f == pytest.approx((quoted("coupling_notes", "1.13"), quoted("coupling_notes", "3.43")), abs=0.005)
    assert f[1] - f[0] == pytest.approx(quoted("coupling_notes", "2.30"), abs=0.005)
    assert math.sqrt(mu) * 1.967 == pytest.approx(quoted("coupling_notes", "2.30"), abs=0.005)
    bare = coupled_model(chain, 2, residual=False)
    assert bare.fn_hz == pytest.approx((quoted("coupling_notes", "1.13"), quoted("coupling_notes", "3.43")), abs=0.005)
    assert m.mass_ratio == pytest.approx(quoted("coupling_notes", "1.27"), abs=0.005)
    assert m.fn_hz == pytest.approx((quoted("coupling_notes", "1.117"), quoted("coupling_notes", "3.339")), abs=5e-4)
    errs = compare_coupled(m, modal_analysis(chain))
    assert [c.fn_full for c in errs] == pytest.approx(
        [quoted("coupling_notes", "1.105"), quoted("coupling_notes", "3.183")], abs=5e-4
    )
    assert [c.error for c in errs] == pytest.approx(
        [quoted("coupling_notes", "1.1 %") / 100, quoted("coupling_notes", "4.9 %") / 100], abs=5e-4
    )
    assert [c.mac for c in errs] == pytest.approx(
        [quoted("coupling_notes", "0.999"), quoted("coupling_notes", "0.958")], abs=5e-4
    )
    assert [c.error for c in compare_coupled(bare, modal_analysis(chain))] == pytest.approx(
        [quoted("coupling_notes", "2.0 %") / 100, quoted("coupling_notes", "7.8 %") / 100], abs=5e-4
    )
    assert B.fn_hz[1] == pytest.approx(quoted("coupling_notes", "5.15"), abs=0.005)
    assert A.fn_hz[1] == pytest.approx(quoted("coupling_notes", "5.15"), abs=0.005)
    # the "Two equal halves" trial: μ = 1.27, the upper mode 4.9% high, a MAC of 0.96
    assert errs[1].mac == pytest.approx(0.96, abs=0.005)


def test_modal_coupling_a_small_mass_ratio_splits():
    """A mass ratio of only 1 % splits two tuned oscillators' modes by 10 %: Ω² = 1 + μ/2 ± √(μ + μ²/4)."""
    mu = quoted("coupling_notes", "1 %") / 100
    lo, hi = (math.sqrt(1 + mu / 2 + s * math.sqrt(mu + mu * mu / 4)) for s in (-1, 1))
    assert 100 * (hi - lo) == pytest.approx(quoted("coupling_notes", "10 %"), abs=0.05)  # of the tuned frequency


def test_modal_coupling_absorber_damping_is_shared():
    s = preset("absorber").system
    machine = s.damping[0] / (2 * math.sqrt(s.stiffness[0] * s.masses[0]))
    assert machine == pytest.approx(quoted("coupling_notes", "0.025"), abs=5e-4)
    assert s.damping[1] == 0  # the absorber none
    r = modal_analysis(s)
    assert [m.zeta_modal for m in r.modes] == pytest.approx(
        [quoted("coupling_notes", "0.012"), quoted("coupling_notes", "0.012")], abs=0.0015
    )


def test_frf_and_coupling_trials():
    from vib_tutorial.core.modal_coupling import coupled_model as model
    from vib_tutorial.course.coupling_trials import TRIALS as COUPLING

    s = ChainSystem.uniform(4)
    _, _, K = s.matrices()
    phi = np.array([m.shape_mass_normalized for m in modal_analysis(s).modes]).T
    w2 = np.array([m.omega_n**2 for m in modal_analysis(s).modes])
    share = phi[0] ** 2 / w2 / np.linalg.inv(K)[0, 0]  # m1's static compliance, mode by mode
    assert share[2:].sum() == pytest.approx(0.24, abs=0.005)
    assert (phi[3, 0] ** 2 / w2[0]) / np.linalg.inv(K)[3, 3] == pytest.approx(0.89, abs=0.005)
    assert abs(phi[2, 1]) < 1e-12  # m3 is a node of mode 2
    errors = {}
    for t in COUPLING:
        system = t.system()
        comparisons = compare_coupled(
            model(system, t.split, t.mode_a, t.mode_b, t.a_mass, True), modal_analysis(system)
        )
        errors[t.name] = [100 * c.error for c in comparisons]
    np.testing.assert_allclose(errors["Two equal halves"][1], 4.9, atol=0.05)
    np.testing.assert_allclose(errors["A light half, tuned"], [0.2, 0.3], atol=0.05)
    np.testing.assert_allclose(errors["The wrong mass for A"], [2.9, -2.2], atol=0.06)
    assert errors["A mode left out (8 masses)"][0] == pytest.approx(-14, abs=0.5)
