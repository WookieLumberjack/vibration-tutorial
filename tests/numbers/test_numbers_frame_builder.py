"""The numbers `theory/frame_builder.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_frame_builder_worked_example():
    import scipy.optimize

    from vib_tutorial.core.frame import STEEL, assemble, cantilever, modes

    frame = cantilever(1.0, 4)
    sec = frame.elements[0].section
    E, rho, A, I = STEEL.E, STEEL.rho, sec.area, sec.inertia
    L = frame.nodes[1].x - frame.nodes[0].x
    assert L == quoted("frame_builder", "0.25")
    assert (A * 1e6, I * 1e12 / 1e5, E * A / 1e6, E * I / 1e3, rho * A) == pytest.approx(
        (
            2500,
            quoted("frame_builder", "5.208"),
            525,
            quoted("frame_builder", "109.4"),
            quoted("frame_builder", "19.63"),
        ),
        abs=0.05,
    )
    assert (E * A / L / 1e9, 12 * E * I / L**3 / 1e6, 6 * E * I / L**2 / 1e6) == pytest.approx(
        (quoted("frame_builder", "2.10"), quoted("frame_builder", "84.0"), quoted("frame_builder", "10.5"))
    )
    assert (4 * E * I / L / 1e6, 2 * E * I / L / 1e6) == pytest.approx(
        (quoted("frame_builder", "1.75"), quoted("frame_builder", "0.875"))
    )
    a = assemble(frame)
    assert (a.K[3, 3] / 1e9, a.K[4, 4] / 1e6, a.K[5, 5] / 1e6, a.K[4, 5]) == pytest.approx(
        (quoted("frame_builder", "4.20"), 168, quoted("frame_builder", "3.50"), 0)
    )
    assert (156 / 420, rho * A * L, a.M[4, 4]) == pytest.approx(
        (quoted("frame_builder", "0.3714"), quoted("frame_builder", "4.906"), quoted("frame_builder", "3.645")),
        abs=5e-4,
    )
    assert int(a.free.sum()) == 12
    _, _, K = a.reduced()
    q = np.linalg.solve(K, 1000.0 * np.eye(12)[:, 10])  # 1000 N up at the tip, v5
    assert (1000 * q[10], 1000 * q[11]) == pytest.approx(
        (quoted("frame_builder", "3.048"), quoted("frame_builder", "4.571")), abs=5e-4
    )
    assert (1000 * 1000 / (3 * E * I), 1000 * 1000 / (2 * E * I)) == pytest.approx(
        (quoted("frame_builder", "3.048"), quoted("frame_builder", "4.571")), abs=5e-4
    )
    from vib_tutorial.core.frame import member_forces

    full = np.zeros(frame.n_dof)
    full[a.free] = q
    forces = member_forces(a, full)  # each beam's moment: F times the distance to the tip, no axial force
    assert forces[:, 1] == pytest.approx([1000, 750, 500, 250], rel=1e-9) and abs(forces[3, 2]) < 1e-6
    assert np.abs(forces[:, 0]).max() < 1e-6
    c = math.sqrt(E * I / (rho * A))
    roots = [scipy.optimize.brentq(lambda b: math.cos(b) * math.cosh(b) + 1, a, a + 2) for a in (1.0, 4.0, 7.0)]
    assert roots == pytest.approx(
        [quoted("frame_builder", "1.875"), quoted("frame_builder", "4.694"), quoted("frame_builder", "7.855")],
        abs=0.0005,
    )
    euler = np.array([b * b * c / (2 * math.pi) for b in roots])
    assert c == pytest.approx(quoted("frame_builder", "74.65"), abs=0.005)
    assert euler == pytest.approx(
        [quoted("frame_builder", "41.78"), quoted("frame_builder", "261.8"), quoted("frame_builder", "733.1")], abs=0.05
    )
    hz = modes(frame).hz
    assert hz[:4] == pytest.approx(
        [quoted("frame_builder", "41.78"), quoted("frame_builder", "262.1"), quoted("frame_builder", "738.7"), 1301],
        abs=0.5,
    )
    assert 100 * (hz[:3] / euler - 1) == pytest.approx(
        [quoted("frame_builder", "0.003 %"), quoted("frame_builder", "0.12 %"), quoted("frame_builder", "0.77 %")],
        abs=0.005,
    )
    bar = math.sqrt(E / rho) / 4
    assert (math.sqrt(E / rho), bar, 100 * (hz[3] / bar - 1)) == pytest.approx(
        (5172, 1293, quoted("frame_builder", "0.6 %")), abs=0.5
    )
    table = {
        1: (quoted("frame_builder", "41.97"), quoted("frame_builder", "413.6"), 1426),
        2: (quoted("frame_builder", "41.80"), quoted("frame_builder", "264.0"), quoted("frame_builder", "893.0")),
        4: (41.78, 262.1, 738.7),
        8: (41.78, 261.8, quoted("frame_builder", "733.5")),
    }
    for parts, row in table.items():
        assert modes(cantilever(1.0, parts)).hz[:3] == pytest.approx(row, rel=6e-4)
