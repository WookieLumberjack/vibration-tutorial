"""The numbers `theory/frf_matrix.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import numpy as np
import pytest
from notes_quoting import quoted
from scipy.signal import find_peaks

from vib_tutorial.core import (
    ChainSystem,
    frf,
    modal_analysis,
    modal_frf_terms,
)


def test_frf_matrix_three_forms_and_residual_mass():
    s = ChainSystem.uniform(4)
    r = modal_analysis(s)
    hi = np.array([60.0, 120.0])  # far above the modes: driving-point accelerance tends to 1/m
    w = 2 * np.pi * hi
    acc = np.abs(-(w**2) * frf(s, hi, 3)[:, 3])
    assert acc[1] == pytest.approx(1 / s.masses[3], rel=0.01)
    # Dropping mode 1 leaves a mass-like error -phi phi / w^2 above it.
    f = np.array([4.0, 5.5])
    w = 2 * np.pi * f
    terms = modal_frf_terms(s, r, exact=False)
    without_1 = sum(t.evaluate(f) for t in terms[1:])[:, 3, 3]
    error = frf(s, f, 3)[:, 3] - without_1
    phi = r.modes[0].shape_mass_normalized[3]
    assert error.real == pytest.approx(-(phi**2) / w**2, rel=0.1)


def test_frf_matrix_antiresonances_of_h22():
    s = ChainSystem.uniform(4)
    s.damping[:] = 0.0
    f = np.linspace(0.5, 8.0, 200001)
    h = np.abs(frf(s, f, 1)[:, 1])
    dips = [float(f[i]) for i in find_peaks(-np.log(h))[0]]
    assert dips == pytest.approx(
        [quoted("frf_matrix", "1.97"), quoted("frf_matrix", "4.50"), quoted("frf_matrix", "5.15")], abs=0.01
    )


def test_frf_matrix_antiresonances_two_cases():
    """Where the dips are: k1 = 200 N/m gives H23 two antiresonances between opposite-signed modes 2 and 3, the
    held pieces' √(400/1)/2π and √(600/1)/2π; mode 2's node at m3 cancels a held frequency in H13 and H33."""
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.view_models import frf_matrix as v

    soft = v.FrfTrial("", "", stiffness=(200.0, 400.0, 400.0, 400.0)).system()
    soft.damping[:] = 0.0
    result = modal_analysis(soft)
    fn = [m.fn_hz for m in result.modes]
    assert fn[1:3] == pytest.approx([quoted("frf_matrix", "2.86"), quoted("frf_matrix", "4.67")], abs=0.005)
    found = v.antiresonances(soft, result, 1, 2)
    assert found.constants[1] * found.constants[2] < 0
    held = [np.sqrt(400 / 1) / (2 * np.pi), np.sqrt(600 / 1) / (2 * np.pi)]
    assert list(found.zeros) == pytest.approx(held, rel=1e-9)
    assert held == pytest.approx([quoted("frf_matrix", "3.18"), quoted("frf_matrix", "3.90")], abs=0.005)
    (pair,) = [p for p in v.pairs(soft, result, found) if p.zeros]
    assert (pair.lower, pair.upper, pair.same, len(pair.zeros)) == (1, 2, False, 2)

    uniform = ChainSystem.uniform(4)
    result = modal_analysis(uniform)
    assert v.antiresonances(uniform, result, 0, 2).zeros == ()
    h33 = v.antiresonances(uniform, result, 2, 2)
    assert h33.hidden == (1,) and len(h33.held) == 3
    assert h33.zeros == pytest.approx([3.183, quoted("frf_matrix", "5.51")], abs=0.005)


def test_frf_matrix_worked_example():
    """The Theory's worked example: H11 of the default chain from the closed-form modes, its static shares, the
    first peak, and the dips as the held 3-mass chain's frequencies, each from the figures it quotes too."""
    import scipy.linalg

    s = ChainSystem.uniform(4)
    M, C, K = s.matrices()
    w2, phi = scipy.linalg.eigh(K, M)
    gamma = np.radians([20, 60, 100, 140])
    p1 = 2 / 3 * np.sin(gamma)
    assert np.abs(phi[0]) == pytest.approx(np.abs(p1))
    assert p1 == pytest.approx([0.2280, 0.5774, 0.6565, 0.4285], abs=0.00005)
    assert p1**2 == pytest.approx([quoted("frf_matrix", "0.0520"), 0.3333, 0.4310, 0.1836], abs=0.00005)
    assert np.sum(p1**2) == pytest.approx(1)
    assert w2 == pytest.approx(
        [quoted("frf_matrix", "48.25"), 400, quoted("frf_matrix", "938.9"), quoted("frf_matrix", "1412.8")], abs=0.05
    )
    share = p1**2 / w2
    assert np.sum(share) == pytest.approx(1 / 400) == np.linalg.inv(K)[0, 0]
    assert share * 1e3 == pytest.approx(
        [
            quoted("frf_matrix", "1.078"),
            quoted("frf_matrix", "0.833"),
            quoted("frf_matrix", "0.459"),
            quoted("frf_matrix", "0.130"),
        ],
        abs=0.0005,
    )
    assert 100 * share * 400 == pytest.approx(
        [
            quoted("frf_matrix", "43.1"),
            quoted("frf_matrix", "33.3"),
            quoted("frf_matrix", "18.4"),
            quoted("frf_matrix", "5.2 %"),
        ],
        abs=0.05,
    )
    assert 100 * share[2:].sum() * 400 == pytest.approx(quoted("frf_matrix", "23.6 %"), abs=0.05)
    assert np.allclose(C, K / 200)
    zeta = np.diag(phi.T @ C @ phi) / (2 * np.sqrt(w2))
    assert zeta == pytest.approx(quoted("frf_matrix", "0.0025") * np.sqrt(w2))
    assert zeta[0] == pytest.approx(quoted("frf_matrix", "0.0174"), abs=0.00005)
    assert zeta[2:] == pytest.approx([quoted("frf_matrix", "0.08"), quoted("frf_matrix", "0.09")], abs=0.005)
    peak = 0.0520 / (2 * 0.0174 * 48.25)
    assert peak == pytest.approx(quoted("frf_matrix", "0.0310"), abs=0.00005)
    assert peak / 0.0025 == pytest.approx(quoted("frf_matrix", "12.4"), abs=0.05)
    h11 = abs(np.linalg.inv(K - w2[0] * M + 1j * np.sqrt(w2[0]) * C)[0, 0])
    assert h11 == pytest.approx(quoted("frf_matrix", "0.0311"), abs=0.00005)
    peaks_hz = np.sqrt(w2) / (2 * np.pi)
    shown = [
        quoted("frf_matrix", "1.105"),
        quoted("frf_matrix", "3.183"),
        quoted("frf_matrix", "4.877"),
        quoted("frf_matrix", "5.982"),
    ]
    assert peaks_hz == pytest.approx(shown, abs=0.0005)
    assert peaks_hz[2:] == pytest.approx([quoted("frf_matrix", "4.88"), quoted("frf_matrix", "5.98")], abs=0.005)
    held = 40 * np.sin(np.array([1, 3, 5]) * np.pi / 14)
    assert np.all((peaks_hz[:-1] < held / (2 * np.pi)) & (held / (2 * np.pi) < peaks_hz[1:]))  # they interlace
    assert held == pytest.approx(
        [quoted("frf_matrix", "8.90"), quoted("frf_matrix", "24.94"), quoted("frf_matrix", "36.04")], abs=0.005
    )
    assert held / (2 * np.pi) == pytest.approx(
        [quoted("frf_matrix", "1.417"), quoted("frf_matrix", "3.969"), quoted("frf_matrix", "5.736")], abs=0.0005
    )
    assert held**2 == pytest.approx(scipy.linalg.eigvalsh(K[1:, 1:], M[1:, 1:]))
    f = np.linspace(0.5, 7.0, 130001)
    h = np.abs(frf(s, f, 0)[:, 0])
    dips = [float(f[i]) for i in find_peaks(-np.log(h))[0]]
    assert dips == pytest.approx(
        [quoted("frf_matrix", "1.42"), quoted("frf_matrix", "3.99")], abs=0.005
    )  # the third is washed out
    assert len(find_peaks(np.log(h))[0]) == 3  # and so is the fourth peak
    assert abs(-((2 * np.pi * 50) ** 2) * frf(s, np.array([50.0]), 0)[0, 0]) == pytest.approx(1, abs=0.01)


def test_transfer_paths():
    """Transfer paths (#689 C-18): two paths that partly cancel, and an interface force from the blocked force."""
    import cmath
    import math

    paths = [3.0, 2.0 * cmath.exp(1j * math.radians(150))]
    assert abs(sum(paths)) == pytest.approx(quoted("frf_matrix", "1.6"), abs=0.05)
    assert abs(paths[0]) > abs(sum(paths)), "silencing the smaller path raises the target"

    def interface(h_source, h_receiver, blocked):
        return h_source / (h_source + h_receiver) * blocked

    assert interface(1e-6, 0.0, 10.0) == pytest.approx(10.0)  # a rigid floor takes the whole blocked force
    assert interface(1e-6, 1e-6, 10.0) == pytest.approx(5.0)  # a floor as soft as the machine, half
