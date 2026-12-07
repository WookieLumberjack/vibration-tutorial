"""The numbers `theory/cms_notes.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core import (
    ChainSystem,
    compare_modes,
    component_mode_synthesis,
    modal_analysis,
)


def cms(interfaces, kept, method="craig-bampton"):
    s = ChainSystem.uniform(8)
    return [
        (c.error, c.mac)
        for c in compare_modes(component_mode_synthesis(s, interfaces, kept, method), modal_analysis(s))
        if c.error is not None
    ]


def test_substructuring_static_shape():
    K, M = np.array([[800.0, -400], [-400, 400]]), np.eye(2)
    w2, shapes = np.linalg.eigh(K)
    assert np.sqrt(w2[0]) / (2 * np.pi) == pytest.approx(quoted("cms_notes", "1.967"), abs=5e-4)
    assert shapes[:, 0] / shapes[1, 0] == pytest.approx([quoted("cms_notes", "0.618"), 1], abs=5e-4)
    together, static = np.array([1.0, 1]), np.linalg.solve(K, [0.0, 1])
    assert static / static[1] == pytest.approx([quoted("cms_notes", "0.5"), 1])
    f = [np.sqrt(v @ K @ v / (v @ M @ v)) / (2 * np.pi) for v in (together, static)]
    assert f == pytest.approx([quoted("cms_notes", "2.25"), quoted("cms_notes", "2.01")], abs=0.005)
    assert [x / 1.967 - 1 for x in f] == pytest.approx(
        [quoted("cms_notes", "14 %") / 100, quoted("cms_notes", "2.3 %") / 100], abs=0.005
    )


def test_substructuring_worked_example():
    import math

    chain = ChainSystem.uniform(4)
    w1 = 2 * math.sqrt(400) * math.sin(math.pi / 8)
    assert (math.sin(math.pi / 8), w1, w1 / (2 * math.pi)) == pytest.approx(
        (0.383, 15.3, quoted("cms_notes", "2.44")), rel=4e-3
    )
    K = np.array([[800.0, -400, 0], [-400, 800, -400], [0, -400, 800]])
    w2, phi = np.linalg.eigh(K)
    assert math.sqrt(w2[0]) == pytest.approx(w1)
    assert abs(phi[:, 0]) == pytest.approx(
        [quoted("cms_notes", "0.5"), quoted("cms_notes", "0.707"), quoted("cms_notes", "0.5")], abs=5e-4
    )
    psi = -np.linalg.solve(K, np.array([0.0, 0, -400]))
    assert psi == pytest.approx([quoted("cms_notes", "0.25"), quoted("cms_notes", "0.5"), quoted("cms_notes", "0.75")])
    assert 1 + psi @ psi == pytest.approx(quoted("cms_notes", "1.875"))
    guyan = math.sqrt(100 / 1.875) / (2 * math.pi)
    true = modal_analysis(chain).modes
    assert (guyan, true[0].fn_hz, guyan / true[0].fn_hz - 1) == pytest.approx(
        (quoted("cms_notes", "1.162"), quoted("cms_notes", "1.105"), quoted("cms_notes", "5.1 %") / 100), abs=5e-4
    )
    coupling = 0.5 * 0.25 + 0.707 * 0.5 + 0.5 * 0.75
    assert w1**2 == pytest.approx(234, abs=0.5)
    assert (coupling, abs(phi[:, 0]) @ psi) == pytest.approx(
        (quoted("cms_notes", "0.854"), quoted("cms_notes", "0.854")), abs=6e-4
    )
    # the 2 x 2 model, by hand and as the page builds it
    Kh, Mh = np.diag([234.0, 100.0]), np.array([[1.0, 0.854], [0.854, 1.875]])
    f_hand = np.sqrt(np.linalg.eigvals(np.linalg.solve(Mh, Kh)).real) / (2 * math.pi)
    assert sorted(f_hand) == pytest.approx([quoted("cms_notes", "1.108"), quoted("cms_notes", "3.27")], abs=0.005)
    m = component_mode_synthesis(chain, [], [1])
    c = compare_modes(m, modal_analysis(chain))
    assert (c[0].error, c[1].error) == pytest.approx(
        (quoted("cms_notes", "0.19 %") / 100, quoted("cms_notes", "2.7 %") / 100), abs=5e-4
    )
    assert c[1].mac == pytest.approx(quoted("cms_notes", "0.96"), abs=0.005)
    assert true[1].fn_hz == pytest.approx(quoted("cms_notes", "3.18"), abs=0.005)
    two = compare_modes(component_mode_synthesis(chain, [], [2]), modal_analysis(chain))
    assert (two[0].error, two[1].error) == pytest.approx(
        (quoted("cms_notes", "0.017 %") / 100, quoted("cms_notes", "0.15 %") / 100), abs=5e-5
    )
    assert component_mode_synthesis(chain, [], [0]).fn_hz[0] == pytest.approx(quoted("cms_notes", "1.162"), abs=5e-4)
    assert [component_mode_synthesis(chain, [], [k]).fn_hz[0] for k in (1, 2, 3)] == pytest.approx(
        [1.1076, 1.1057, 1.1055], abs=5e-5
    )
    assert all(
        abs(x.error) < 1e-9 for x in compare_modes(component_mode_synthesis(chain, [], [3]), modal_analysis(chain))
    )


@pytest.mark.parametrize(
    ("interfaces", "kept", "method", "mode", "error", "tol"),
    [
        ([], [0], "craig-bampton", 1, 0.073, 0.001),  # Guyan, +7.3%
        ([], [1], "craig-bampton", 1, 0.0033, 0.0001),
        ([], [1], "craig-bampton", 2, 0.074, 0.001),
        ([], [2], "craig-bampton", 3, 0.044, 0.001),
        ([], [1], "rubin", 2, 0.16, 0.005),
        ([3], [1, 1], "craig-bampton", 4, 0.07, 0.002),
        ([3], [2, 2], "craig-bampton", 6, 0.027, 0.001),
        ([6], [1, 0], "craig-bampton", 3, 0.51, 0.01),
        ([3], [1, 1], "rubin", 4, 0.10, 0.005),
        ([3], [1, 1], "macneal", 1, 0.006, 0.001),
        ([3], [1, 1], "macneal", 2, 0.22, 0.005),
        ([3], [9, 9], "macneal", 6, 0.66, 0.005),
    ],
)
def test_substructuring_try_it(interfaces, kept, method, mode, error, tol):
    assert cms(interfaces, kept, method)[mode - 1][0] == pytest.approx(error, abs=tol)


def test_substructuring_a_light_interior():
    """The notes' light interior: 8 masses, m1–m3 0.05 kg, the interface at m4, driven at A's first
    fixed-interface frequency, 10.9 Hz (m1–m3 on k1–k4 with m4 held)."""
    s = ChainSystem.uniform(8)
    s.masses[:3] = quoted("cms_notes", "0.05")
    M, _, K = s.matrices()
    held = np.sqrt(np.sort(np.linalg.eigvals(np.linalg.solve(M[:3, :3], K[:3, :3])).real)) / (2 * math.pi)
    assert held[0] == pytest.approx(quoted("cms_notes", "10.9"), abs=0.05)
    # the steady state there, driven at the tip: the true chain, the coupled reduced model (no modes in A, 1 in
    # B), and each interior re-solved with the coupled boundary motion imposed (the enhanced recovery)
    w = 2 * math.pi * held[0]
    force = np.eye(8)[7]

    def dynamic(M, C, K):
        return K - w * w * M + 1j * w * C

    M, C, K = s.matrices()
    x = np.linalg.solve(dynamic(M, C, K), force)
    model = component_mode_synthesis(s, [3], [0, 1])
    coupled = model.T @ np.linalg.solve(dynamic(model.M, model.C, model.K), model.T.T @ force)

    def enhanced(inside, boundary):
        ii, ib = np.ix_(inside, inside), np.ix_(inside, boundary)
        return -np.linalg.solve(dynamic(M[ii], C[ii], K[ii]), (K[ib] + 1j * w * C[ib]) @ coupled[boundary])

    tip = abs(x[7])
    assert 100 * abs(x[3]) / tip == pytest.approx(quoted("cms_notes", "0.012 %"), abs=5e-4)  # A holds it still
    assert 100 * abs(coupled[3]) / tip == pytest.approx(quoted("cms_notes", "9 %"), abs=0.5)
    assert 100 * (1 - abs(coupled[7]) / tip) == pytest.approx(quoted("cms_notes", "15 %"), abs=0.5)
    in_a, in_b = enhanced([0, 1, 2], [3]), enhanced([4, 5, 6], [3, 7])
    off_enhanced, off_coupled = abs(in_a[0] - x[0]), abs(coupled[0] - x[0])
    assert off_enhanced / off_coupled == pytest.approx(quoted("cms_notes", "4.9"), abs=0.05)
    assert 100 * off_enhanced / tip == pytest.approx(quoted("cms_notes", "11 %"), abs=0.5)
    assert 100 * off_coupled / tip == pytest.approx(quoted("cms_notes", "2.3 %"), abs=0.05)
    assert 100 * abs(in_b[2] - x[6]) / tip == pytest.approx(quoted("cms_notes", "1.7 %"), abs=0.05)
    assert 100 * abs(coupled[6] - x[6]) / tip == pytest.approx(quoted("cms_notes", "34 %"), abs=0.5)
