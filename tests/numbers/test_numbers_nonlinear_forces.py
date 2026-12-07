"""The numbers `theory/nonlinear_forces.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import numpy as np
import pytest
from notes_quoting import quoted


def test_nonlinear_forces_worked_example():
    from vib_tutorial.core import force_id as fid
    from vib_tutorial.core import nonlinear_test as nl
    from vib_tutorial.core.test_planning import undamped_modes
    from vib_tutorial.gui.nonlinear_forces import BAND, STEPS, TRIALS, chain

    s = chain()
    assert (s.masses[0], s.stiffness[0], s.damping[0]) == (1.0, 1000.0, 4.0)
    hz, phi = undamped_modes(s)
    w1 = 2 * np.pi * hz[0]
    assert (hz[0], w1) == pytest.approx(
        (quoted("nonlinear_forces", "2.240"), quoted("nonlinear_forces", "14.07")), abs=5e-3
    )
    assert w1**2 == pytest.approx(quoted("nonlinear_forces", "198.1"), abs=0.05)
    assert phi[:, 0] == pytest.approx(
        [
            quoted("nonlinear_forces", "0.3280"),
            quoted("nonlinear_forces", "0.5910"),
            quoted("nonlinear_forces", "0.7370"),
        ],
        abs=5e-5,
    )
    assert s.damping[0] / s.stiffness[0] == quoted("nonlinear_forces", "0.004")
    assert 0.004 * 14.07 / 2 == pytest.approx(quoted("nonlinear_forces", "0.02814"), abs=5e-6)
    assert 0.7370**2 / (2 * 0.02814 * 198.1) == pytest.approx(quoted("nonlinear_forces", "0.0487"), abs=5e-5)
    freqs = np.linspace(BAND[0] * hz[0], BAND[1] * hz[0], STEPS)
    assert freqs[1] - freqs[0] == pytest.approx(quoted("nonlinear_forces", "0.0094"), abs=5e-5)
    linear = nl.stepped_sine(s, nl.Element(), 2, 1.0, freqs)
    assert np.abs(linear.X[:, 2]).max() == pytest.approx(quoted("nonlinear_forces", "0.0487"), abs=5e-5)
    # the cubic spring's lean at 0.5 N
    cubic = TRIALS[1].element
    assert cubic.k3 == 2e6 and cubic.spring == 0
    sweep = nl.stepped_sine(s, cubic, 2, quoted("nonlinear_forces", "0.5"), freqs)
    i = int(np.argmax(np.abs(sweep.X[:, 2])))
    assert sweep.hz[i] == pytest.approx(quoted("nonlinear_forces", "2.319"), abs=5e-4)
    assert 1000 * abs(sweep.X[i, 0]) == pytest.approx(quoted("nonlinear_forces", "9.82"), abs=5e-3)
    assert abs(sweep.X[i, 2]) / 0.5 == pytest.approx(quoted("nonlinear_forces", "0.0483"), abs=5e-5)
    assert 9.82 / 1000 == pytest.approx(quoted("nonlinear_forces", "0.00982"))
    assert 0.75 * 2e6 * 0.00982**2 == pytest.approx(quoted("nonlinear_forces", "144.6"), abs=0.05)
    assert phi[0, 0] ** 2 == pytest.approx(quoted("nonlinear_forces", "0.1076"), abs=5e-5)
    assert 198.1 + 144.6 * 0.1076 == pytest.approx(quoted("nonlinear_forces", "213.7"), abs=0.05)
    assert (np.sqrt(213.7), np.sqrt(213.7) / (2 * np.pi)) == pytest.approx(
        (quoted("nonlinear_forces", "14.62"), quoted("nonlinear_forces", "2.326")), abs=5e-3
    )
    # friction's fade
    t = TRIALS[3]
    assert t.friction[2] == quoted("nonlinear_forces", "0.1")
    assert t.levels[0] == quoted("nonlinear_forces", "0.2")
    assert t.levels[2] == 2.0
    for F, X3, ceq, tol, added, peak in (
        (
            0.2,
            quoted("nonlinear_forces", "3.55"),
            quoted("nonlinear_forces", "2.55"),
            5e-3,
            quoted("nonlinear_forces", "1.39"),
            quoted("nonlinear_forces", "0.0177"),
        ),
        (
            2.0,
            quoted("nonlinear_forces", "91.2"),
            quoted("nonlinear_forces", "0.099"),
            5e-4,
            quoted("nonlinear_forces", "0.054"),
            quoted("nonlinear_forces", "0.0456"),
        ),
    ):
        sw = nl.stepped_sine(t.system(), t.element, 2, F, freqs)
        i = int(np.argmax(np.abs(sw.X[:, 2])))
        assert sw.hz[i] == pytest.approx(quoted("nonlinear_forces", "2.234"), abs=5e-4)
        assert 2 * np.pi * sw.hz[i] == pytest.approx(quoted("nonlinear_forces", "14.04"), abs=5e-3)
        assert 1000 * abs(sw.X[i, 2]) == pytest.approx(X3, abs=0.05)
        assert 4 * 0.1 / (np.pi * 14.04 * X3 / 1000) == pytest.approx(ceq, abs=tol)
        assert F > 1 or X3 / 1000 == pytest.approx(quoted("nonlinear_forces", "0.00355"))
        assert ceq * 0.7370**2 == pytest.approx(added, abs=tol)
        total = 0.004 * 198.1 + ceq * 0.7370**2
        assert 0.7370**2 / (14.07 * total) == pytest.approx(peak, abs=5e-5)
        assert abs(sw.X[i, 2]) / F == pytest.approx(peak, abs=5e-5)
    assert (0.004 * 198.1, 0.7370**2, 0.79 + 1.39) == pytest.approx(
        (quoted("nonlinear_forces", "0.79"), quoted("nonlinear_forces", "0.5432"), quoted("nonlinear_forces", "2.18")),
        abs=5e-3,
    )
    # force identification
    t = TRIALS[6]
    h = fid.step_for(s)
    assert (fid.SAMPLES, h * 1000, h * fid.SAMPLES, 4 / hz[0]) == pytest.approx(
        (
            300,
            quoted("nonlinear_forces", "5.95"),
            quoted("nonlinear_forces", "1.79"),
            quoted("nonlinear_forces", "1.79"),
        ),
        abs=5e-3,
    )
    truth = fid.force_history(t.shape, fid.SAMPLES, h, t.width)
    G = fid.markov(s, t.hit, t.sensors, t.output, h, fid.SAMPLES)
    assert t.sensors == (0,)
    assert t.output is fid.Output.DISPLACEMENT
    assert t.noise == quoted("nonlinear_forces", "2 %")  # %
    p = fid.set_up(G, truth, t.noise / 100)
    assert (p.s[0] * 1e3, p.s[-3] * 1e10) == pytest.approx((7.7, quoted("nonlinear_forces", "1.4")), rel=0.02)
    assert p.s[-2] < 1e-17
    assert np.log10(p.s[0] / p.s[-3]) == pytest.approx(quoted("nonlinear_forces", "7.7"), abs=0.05)
    assert p.noise * 1e4 == pytest.approx(quoted("nonlinear_forces", "1.70"), abs=5e-3)
    lam = fid.l_curve(p).corner
    assert lam * 1e5 == pytest.approx(quoted("nonlinear_forces", "5.44"), abs=5e-3)
    assert 10**t.log_lam == pytest.approx(lam, abs=5e-8)
    assert int((p.s > lam).sum()) == 37
    f = fid.tikhonov(p, lam)
    assert np.linalg.norm(G @ f - p.y) * 1e4 == pytest.approx(quoted("nonlinear_forces", "1.63"), abs=5e-3)
    assert 100 * fid.error(f, truth) == pytest.approx(quoted("nonlinear_forces", "15 %"), abs=0.5)
    assert (f.max(), truth.max()) == pytest.approx(
        (quoted("nonlinear_forces", "0.95"), quoted("nonlinear_forces", "0.997")), abs=5e-3
    )
    ld = fid.discrepancy(p)
    fd = fid.tikhonov(p, ld)
    assert ld * 1e4 == pytest.approx(quoted("nonlinear_forces", "1.27"), abs=5e-3) and int((p.s > ld).sum()) == 34
    assert np.linalg.norm(G @ fd - p.y) == pytest.approx(p.noise, rel=1e-3)
    assert 100 * fid.error(fd, truth) == pytest.approx(quoted("nonlinear_forces", "18 %"), abs=0.5)
    t = TRIALS[7]
    G = fid.markov(s, t.hit, t.sensors, t.output, h, fid.SAMPLES)
    p = fid.set_up(G, truth, t.noise / 100)
    assert G[0, 0] == pytest.approx(quoted("nonlinear_forces", "0.98"), abs=5e-3)
    assert np.log10(p.s[0] / p.s[-1]) == pytest.approx(quoted("nonlinear_forces", "3.0"), abs=0.05)
    assert 10**t.log_lam == pytest.approx(quoted("nonlinear_forces", "0.024"), abs=5e-4)
    assert 100 * fid.error(fid.tikhonov(p, 10**t.log_lam), truth) < quoted("nonlinear_forces", "6 %")
