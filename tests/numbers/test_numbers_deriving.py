"""The numbers `theory/deriving.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_deriving_trials():
    """The disc on the block's and the double pendulum's Things to try, against the live runs they set up."""

    from vib_tutorial.core.disc_block import DiscBlock, Shape, pull
    from vib_tutorial.core.double_pendulum import DoublePendulum, modes
    from vib_tutorial.course import deriving_trials as dt
    from vib_tutorial.view_models.deriving import disc_block
    from vib_tutorial.view_models.live_disc_block import COL, LiveDiscBlock
    from vib_tutorial.view_models.live_double_pendulum import COL as PC
    from vib_tutorial.view_models.live_double_pendulum import LiveDoublePendulum

    def run(t, seconds):
        live = LiveDiscBlock(disc_block(t))
        live.hold(t.pull1 / 1000, t.pull2 / 1000)
        live.let_go()
        for _ in range(round(60 * seconds)):
            live.advance(1 / 60)
        n = live.record.size
        return live, live.record.t[:n], live.record.y[:n]

    by = {t.name: t for t in dt.TRIALS}
    p = DiscBlock()
    assert p.sliding == pytest.approx(0.589, abs=5e-4) and 2000 * p.sliding / p.k1 == pytest.approx(2.94, abs=0.005)
    live, t, y = run(by["Pull the block and let go"], 6.0)
    assert live.stuck and y[:, COL["stuck"]][t < 1.0].sum() == 0  # it slides a while, then sticks for good
    # no friction: two modes in equal parts, 10 mm each, beating at their difference
    (f1, f2), phi = p.modes()
    assert (f1, f2) == pytest.approx((1.52, 2.53), abs=0.005) and f2 - f1 == pytest.approx(1.01, abs=0.005)
    a = np.linalg.solve(phi, [0.02, 0.0])
    assert np.abs(a * phi[0]) == pytest.approx([0.01, 0.01], abs=1e-9)
    assert p.separate_frequencies() == pytest.approx((1.84, 1.84), abs=0.005)
    ring, slider = DiscBlock(shape=Shape.RING), DiscBlock(shape=Shape.SLIDER)
    assert ring.spin == 1.0 and ring.disc + ring.spin == 2.0
    assert ring.frequencies() == pytest.approx((1.42, 2.25), abs=0.005)
    assert slider.frequencies() == pytest.approx((1.59, 3.18), abs=0.005)
    assert DiscBlock(radius=0.2).frequencies() == pytest.approx((f1, f2))
    # the floor holds the block, then the disc breaks it loose
    holds, loose = DiscBlock(friction=0.3), DiscBlock(friction=0.1)
    push = abs(pull(holds, np.array([0.0, 0.03, 0.0, 0.0])))
    assert holds.sliding == pytest.approx(8.83, abs=0.005) and push == pytest.approx(4.0)
    assert loose.sliding == pytest.approx(2.94, abs=0.005)
    live, t, y = run(by["The floor holds the block"], 3.0)
    assert np.all(y[:, COL["x"]] == 0)
    live, t, y = run(by["The disc breaks it loose"], 5.0)
    stuck = y[:, COL["stuck"]]
    assert stuck[0] == 0 and np.count_nonzero(np.diff(stuck)) >= 4 and np.all(stuck[t > 1.0] == 1)
    assert live.books["released"] > 0 and y[-1, COL["heat"]] > 0
    # the double pendulum
    q = DoublePendulum()
    slow, _ = modes(q)
    assert slow.frequency == pytest.approx(0.540, abs=5e-4) and slow.ratio == pytest.approx(math.sqrt(2))
    assert 10 * math.sqrt(2) == pytest.approx(14.1, abs=0.05)
    pl = LiveDoublePendulum()
    pl.hold(math.radians(120), math.radians(150))
    pl.let_go()
    for _ in range(600):
        pl.advance(1 / 60)
    n = pl.record.size
    yy = pl.record.y[:n]
    from vib_tutorial.core.double_pendulum import Divergence

    gap = np.abs(np.angle(np.exp(1j * (yy[:, [PC["th1"], PC["th2"]]] - yy[:, [PC["twin1"], PC["twin2"]]])))).sum(1)
    doubling = Divergence(pl.record.t[:n], gap).doubling_time()
    assert 0.25 < doubling < 0.42 and gap[-1] > 1.0  # "about every third of a second", past a radian in ten


def test_deriving_pendulum_trials():
    from vib_tutorial.core.double_pendulum import (
        Angles,
        DoublePendulum,
        matrices,
        modes,
        newton,
        slipped,
        swing,
    )
    from vib_tutorial.core.pendulum import measured_period

    p = DoublePendulum()
    slow, fast = modes(p)
    assert (slow.frequency, fast.frequency) == pytest.approx(
        (quoted("deriving", "0.540"), quoted("deriving", "1.30")), abs=0.005
    )
    assert (slow.ratio, fast.ratio) == pytest.approx((1.41, -1.41), abs=0.005)
    assert p.separate_frequencies() == pytest.approx(
        (quoted("deriving", "0.705"), quoted("deriving", "0.705")), abs=0.0005
    )
    assert matrices(p).M[0, 1] == pytest.approx(0.25) and matrices(p).K[0, 1] == 0
    np.testing.assert_allclose(newton(p).M, [[0.5, 0], [0.5, 0.5]])
    s = slipped(p)
    wrong = np.sqrt(np.linalg.eigvals(np.linalg.solve(s.M, s.K)).real) / (2 * np.pi)
    assert wrong == pytest.approx((0.705, 0.705), abs=0.0005)
    bend = matrices(p, Angles.RELATIVE)
    assert (bend.K[0, 1], bend.M[0, 0]) == pytest.approx((4.91, 1.25), abs=0.005)
    assert [m.frequency for m in modes(p, Angles.RELATIVE)] == pytest.approx((0.540, 1.30), abs=0.005)
    r = swing(p, tuple(np.radians((40, 56.6))), 20.0)
    assert measured_period(r.t, r.whole[:, 0]) == pytest.approx(1.924, abs=0.0005)
    assert measured_period(r.t, r.linear[:, 0]) == pytest.approx(1.853, abs=0.0005)
    assert 100 * (1.924 / 1.853 - 1) == pytest.approx(quoted("deriving", "4 %"), abs=0.5)  # "about 4 %"


def test_deriving_worked_example():
    """The notes' worked example: the disc on the block as the page opens, and the double pendulum's line."""

    from vib_tutorial.core.disc_block import Coordinates, DiscBlock
    from vib_tutorial.core.double_pendulum import DoublePendulum, matrices
    from vib_tutorial.view_models.deriving import DerivingTrial, disc_block, disc_info, frequencies_html

    p = disc_block(DerivingTrial("", ""))
    assert p == DiscBlock() and p.friction == quoted("deriving", "0.02") and p.c2 == quoted("deriving", "0.5")
    M, _, K = p.matrices()
    assert p.spin == quoted("deriving", "0.5") and (M[0, 0], M[0, 1], M[1, 1]) == (3.0, 1.0, quoted("deriving", "1.5"))
    assert math.sqrt(400 / 3) == pytest.approx(quoted("deriving", "11.55"), abs=0.005)
    assert math.sqrt(200 / 1.5) == pytest.approx(11.55, abs=0.005)
    assert p.separate_frequencies() == pytest.approx((quoted("deriving", "1.84"), 1.84), abs=0.005)
    assert M[0, 0] * M[1, 1] == quoted("deriving", "4.5")
    a, b, c = 3.5, 1200.0, 80_000.0
    root = math.sqrt(b * b - 4 * a * c)
    w2 = ((b - root) / (2 * a), (b + root) / (2 * a))
    assert w2 == pytest.approx((quoted("deriving", "90.62"), quoted("deriving", "252.2")), abs=0.05)
    f = p.frequencies()
    assert f == pytest.approx((quoted("deriving", "1.52"), quoted("deriving", "2.53")), abs=0.005)
    html = frequencies_html(M, K)
    assert "3.5 ω⁴ − 1200 ω² + 80,000 = 0" in html and "90.62 and 252.2" in html and "1.52 and 2.53 Hz" in html
    assert 3 * w2[0] == pytest.approx(quoted("deriving", "271.8"), abs=0.05)
    assert 3 * w2[1] == pytest.approx(quoted("deriving", "756.7"), abs=0.05)
    ratios = ((400 - 271.8) / 90.62, (400 - 756.7) / 252.2)
    assert ratios == pytest.approx((quoted("deriving", "1.41"), -1.41), abs=0.005)
    _, phi = p.modes()
    assert phi[1, 0] / phi[0, 0] == pytest.approx(ratios[0], abs=0.005)
    assert p.normal == pytest.approx(quoted("deriving", "29.43")) and p.gravity == quoted("deriving", "9.81")
    assert p.sliding == pytest.approx(quoted("deriving", "0.589"), abs=5e-4)
    assert 1000 * p.sliding / p.k1 == pytest.approx(quoted("deriving", "1.47"), abs=0.005)
    Ma, _, Ka = p.matrices(Coordinates.ABSOLUTE)
    np.testing.assert_allclose(Ma, [[quoted("deriving", "2.5"), -0.5], [-0.5, 1.5]])
    np.testing.assert_allclose(Ka, [[600, -200], [-200, 200]])
    assert "f = 1.52 and 2.53 Hz" in disc_info(p) and "0.589 N" in disc_info(p)
    q = DoublePendulum()
    w2q = np.sort(np.linalg.eigvals(np.linalg.solve(matrices(q).M, matrices(q).K)).real)
    assert w2q == pytest.approx((quoted("deriving", "11.49"), quoted("deriving", "66.99")), abs=0.005)
    assert (2 - math.sqrt(2)) * 9.81 / 0.5 == pytest.approx(11.49, abs=0.005)
    assert np.sqrt(w2q) / (2 * math.pi) == pytest.approx((0.540, quoted("deriving", "1.30")), abs=0.005)
