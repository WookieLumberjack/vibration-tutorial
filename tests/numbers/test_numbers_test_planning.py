"""The numbers `theory/test_planning.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import numpy as np
import pytest
from notes_quoting import quoted

from vib_tutorial.core import (
    ChainSystem,
)


def test_test_planning_worked_example():
    from vib_tutorial.core.modal import mac
    from vib_tutorial.core.test_planning import (
        Method,
        driving_point_residue,
        ods,
        ods_parts,
        place,
        quality,
        shares,
        undamped_modes,
    )
    from vib_tutorial.course.planning_figures import ellipse_axes

    chain = ChainSystem.uniform(4)
    assert (chain.masses[0], chain.stiffness[0], chain.damping[0]) == (1.0, 400.0, 2.0)
    hz, phi = undamped_modes(chain)
    assert hz == pytest.approx(
        [
            quoted("test_planning", "1.105"),
            quoted("test_planning", "3.183"),
            quoted("test_planning", "4.877"),
            quoted("test_planning", "5.982"),
        ],
        abs=5e-4,
    )
    T = phi[:, :3]
    four = phi[:, 3] * np.sign(phi[1, 3])
    assert four == pytest.approx(
        [
            -quoted("test_planning", "0.4285"),
            quoted("test_planning", "0.6565"),
            -quoted("test_planning", "0.5774"),
            quoted("test_planning", "0.2280"),
        ],
        abs=5e-5,
    )
    E = shares(T)
    assert E == pytest.approx(1 - four**2) and E.sum() == pytest.approx(3)
    assert E == pytest.approx(
        [
            quoted("test_planning", "0.816"),
            quoted("test_planning", "0.569"),
            quoted("test_planning", "0.667"),
            quoted("test_planning", "0.948"),
        ],
        abs=5e-4,
    )
    for method in (Method.EFI, Method.EFI_DPR, Method.EVEN):
        p = place(T, hz[:3], method, 3)
        assert list(p.sensors + 1) == [1, 3, 4]
    assert [s.dropped for s in place(T, hz[:3], Method.EFI, 3).steps] == [1]
    assert driving_point_residue(T, hz[:3]).shape == (4,)
    q = quality(T, np.array([0, 2, 3]))
    assert q.information == pytest.approx(1 - E[1])
    assert 100 * q.information == pytest.approx(quoted("test_planning", "43.1 %"), abs=0.05)
    a = T[1] * np.sign(T[1, 0])
    assert a == pytest.approx(
        [quoted("test_planning", "0.4285"), quoted("test_planning", "0.5774"), -quoted("test_planning", "0.2280")],
        abs=5e-5,
    )
    assert 1 - 0.569 == pytest.approx(quoted("test_planning", "0.431"))
    assert 1 + a**2 / 0.431 == pytest.approx(
        [quoted("test_planning", "1.43"), quoted("test_planning", "1.77"), quoted("test_planning", "1.12")], abs=0.005
    )
    assert q.noise == pytest.approx(
        [quoted("test_planning", "1.19"), quoted("test_planning", "1.33"), quoted("test_planning", "1.06")], abs=0.005
    )
    assert int(np.argmax(q.noise)) == 1 and int(np.argmax(a**2)) == 1
    assert (0.2280 * 0.5774 - 0.6565 * 0.5774, 0.2280**2 + 0.5774**2 + 0.6565**2) == pytest.approx(
        (quoted("test_planning", "0.1316") - quoted("test_planning", "0.3790"), quoted("test_planning", "0.8164")),
        abs=2e-4,
    )
    assert 0.5774**2 + 0.5774**2 == pytest.approx(quoted("test_planning", "0.6667"), abs=1e-4)
    assert (0.1316 - 0.3790) ** 2 / (0.8164 * 0.6667) == pytest.approx(quoted("test_planning", "0.112"), abs=5e-4)
    assert q.auto_mac[0, 1] == pytest.approx(quoted("test_planning", "0.112"), abs=5e-4) and q.worst == q.auto_mac[0, 1]
    assert quality(T, np.array([0, 1, 2])).information == pytest.approx(quoted("test_planning", "0.052"), abs=5e-4)
    # the figure's ellipses: a circle, a little larger, long and thin
    sizes = [np.sqrt(np.linalg.eigvalsh(c)) for c in ellipse_axes()]
    assert sizes[0] == pytest.approx([1, 1]) and 1 < sizes[1].max() < 2 < 3 < sizes[2].max()
    # where to excite: mass 3 is mode 2's node, mass 4 has every target
    assert abs(T[2, 1]) < 1e-12
    assert np.abs(T[3]) == pytest.approx(
        [quoted("test_planning", "0.6565"), quoted("test_planning", "0.5774"), quoted("test_planning", "0.4285")],
        abs=5e-5,
    )
    # the ODS at the page's 1.105 Hz, force and reference on mass 4
    f = round(float(hz[0]), 3)
    assert f == quoted("test_planning", "1.105")
    w1, w = 2 * np.pi * hz[0], 2 * np.pi * f
    assert (w1, w, w1**2, w**2) == pytest.approx(
        (
            quoted("test_planning", "6.946"),
            quoted("test_planning", "6.943"),
            quoted("test_planning", "48.25"),
            quoted("test_planning", "48.20"),
        ),
        abs=5e-3,
    )
    assert chain.damping[0] / chain.stiffness[0] == quoted("test_planning", "0.005")
    assert w1**2 - w**2 == pytest.approx(quoted("test_planning", "0.04"), abs=0.005)
    assert w * 0.005 * w1**2 == pytest.approx(quoted("test_planning", "1.675"), abs=5e-4)
    assert 0.6565**2 == pytest.approx(quoted("test_planning", "0.4310"), abs=5e-5)
    x = ods(chain, 3, f)
    assert -np.degrees(np.angle(x[3])) == pytest.approx(88, abs=0.5)
    parts = ods_parts(chain, 3, f)
    share = np.max(np.abs(parts), axis=0) / np.max(np.abs(x))
    assert share[0] == pytest.approx(1, abs=5e-4) and share[1] == pytest.approx(
        quoted("test_planning", "0.0037"), abs=5e-5
    )
    assert mac(x, phi[:, 0]) == pytest.approx(1, abs=5e-4)
    assert np.abs(x) / np.abs(x).max() == pytest.approx(
        [quoted("test_planning", "0.347"), quoted("test_planning", "0.652"), quoted("test_planning", "0.879"), 1],
        abs=5e-4,
    )
    assert np.abs(phi[:, 0]) / np.abs(phi[:, 0]).max() == pytest.approx(np.abs(x) / np.abs(x).max(), abs=5e-4)
    assert np.abs(phi[[0, 2, 3], 0]) == pytest.approx(
        [quoted("test_planning", "0.2280"), quoted("test_planning", "0.5774"), quoted("test_planning", "0.6565")],
        abs=5e-5,
    )
    assert int(np.argmax(np.abs(x))) == 3
    # building it from rest: the error dies as mode 1's free vibration, from the fit's middle two periods back
    sigma = 0.005 * w1**2 / 2
    assert sigma == pytest.approx(quoted("test_planning", "0.1206"), abs=5e-5)
    assert 1 / sigma == pytest.approx(quoted("test_planning", "8.29"), abs=5e-3)
    assert np.log(100) == pytest.approx(quoted("test_planning", "4.6"), abs=0.05)
    assert np.log(100) / sigma == pytest.approx(quoted("test_planning", "38.2"), abs=0.05)
    assert 2 / f == pytest.approx(quoted("test_planning", "1.8"), abs=0.05)


def test_test_planning_opening_builds_its_ods_live():
    from vib_tutorial.view_models.planning import PlanningState, live, ods_view, plan, readout, resolve

    chain = ChainSystem.uniform(4)
    s = resolve(PlanningState("", ""), chain)
    assert (s.hz, s.force, s.reference) == (1.105, 3, 3)
    p = plan(s, chain)
    run = live(s, chain, p)
    errors = {}
    for t in (20.0, 39.5, 40.5):
        while run.t < t:
            run.advance(1.0)
        view = ods_view(run, p)
        errors[t] = view.error
        if t == 20.0:
            assert 100 * view.error == pytest.approx(quoted("test_planning", "11 %"), abs=0.5)
            assert view.error == pytest.approx(np.exp(-0.1206 * (run.t - 1.8)), rel=0.05)
    assert errors[39.5] > quoted("test_planning", "1 %") / 100 > errors[40.5]
    assert readout(run, ods_view(run, p)).startswith("Settled. At 1.105 Hz, a force on mass 4: MAC 1 with mode 1")
