"""The numbers `theory/rotor_builder.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import pytest
from notes_quoting import quoted


def test_rotor_builder_worked_example():
    """Rotor builder's worked example's first steps (the shaft alone, Things to try 1) and its mesh convergence."""
    import dataclasses

    from vib_tutorial.core import rotor_builder as rb
    from vib_tutorial.course.rotor_builder_trials import TRIALS

    rotor = TRIALS[0].rotor
    s = rotor.sections[0]
    mat = s.material
    assert (mat.E, mat.nu, mat.rho, s.outer, s.inner, len(rotor.sections), s.elements) == (
        210e9,
        quoted("rotor_builder", "0.3"),
        7850.0,
        0.05,
        0.0,
        4,
        3,
    )
    asm = rb.assemble(rotor)
    assert rotor.nodes.size == 13 and asm.M.shape == (52, 52)
    assert round(s.area * 1e6, 1) == quoted("rotor_builder", "1963.5") and round(s.inertia * 1e7, 3) == quoted(
        "rotor_builder", "3.068"
    )
    ei, rho_a, length = mat.E * s.inertia, mat.rho * s.area, 1.0
    assert round(ei / 1e3, 2) == quoted("rotor_builder", "64.43") and round(rho_a, 2) == quoted(
        "rotor_builder", "15.41"
    )
    hz = rb.modes(asm, 0.0).hz
    from vib_tutorial.core.rotor_builder_sweep import CRITICALLY_DAMPED
    from vib_tutorial.view_models.rotor_builder import API_LOG_DEC

    assert API_LOG_DEC == quoted("rotor_builder", "0.1") and 100 * CRITICALLY_DAMPED == quoted(
        "rotor_builder", "20 %"
    )  # API 684's
    assert 1 / (2 * CRITICALLY_DAMPED) == quoted("rotor_builder", "2.5")  # the amplification factor there
    assert [round(f, 2) for f in hz[:6]] == [101.25, 101.25, 401.5, 401.5, 891.33, 891.33]
    eb = rb.modes(rb.assemble(dataclasses.replace(rotor, theory=rb.Theory.RAYLEIGH)), 0.0).hz
    assert [round(eb[0], 2), round(eb[4], 1)] == [101.48, 908.0]
    euler = [n * n * math.pi / 2 * math.sqrt(ei / (rho_a * length**4)) for n in (1, 2, 3)]
    assert [round(euler[0], 2), round(euler[1], 1), round(euler[2], 1)] == [101.56, 406.2, 914.0]
    rg = s.outer / 4
    assert rg == pytest.approx(math.sqrt(s.inertia / s.area)) and rg == 0.0125
    rot = [0.5 * (n * math.pi * rg / length) ** 2 for n in (1, 3)]
    assert [round(100 * rot[0], 3), round(100 * rot[1], 2)] == [
        quoted("rotor_builder", "0.077 %"),
        quoted("rotor_builder", "0.69 %"),
    ]
    assert [round(euler[0] * (1 - rot[0]), 2), round(euler[2] * (1 - rot[1]), 1)] == [
        101.48,
        quoted("rotor_builder", "907.7"),
    ]
    assert round(s.kappa, 3) == quoted("rotor_builder", "0.886") and round(mat.E / mat.G, 1) == quoted(
        "rotor_builder", "2.6"
    )
    factor = 1 + mat.E / (s.kappa * mat.G)
    assert round(factor, 3) == quoted("rotor_builder", "3.933")
    assert [round(100 * rot[0] * factor, 2), round(100 * rot[1] * factor, 1)] == [
        quoted("rotor_builder", "0.30 %"),
        quoted("rotor_builder", "2.7 %"),
    ]
    assert [round(euler[0] * (1 - rot[0] * factor), 2), round(euler[2] * (1 - rot[1] * factor), 1)] == [
        101.25,
        quoted("rotor_builder", "889.1"),
    ]

    def phi(span: float) -> float:
        return 12 * ei / (s.kappa * mat.G * s.area * span**2)

    assert round(length / 12 * 1e3, 1) == quoted("rotor_builder", "83.3") and round(phi(length / 12), 3) == quoted(
        "rotor_builder", "0.792"
    )
    assert round(phi(length), 4) == quoted("rotor_builder", "0.0055") and phi(length / 3) == pytest.approx(
        9 * phi(length)
    )

    # Timoshenko's exact pinned frequencies (the 2 × 2 determinant), and the mesh converging on them.
    def exact(n: int) -> float:
        k, kg = n * math.pi / length, s.kappa * mat.G * s.area
        a, rho_i = rho_a * mat.rho * s.inertia, mat.rho * s.inertia
        b = -(rho_a * (ei * k * k + kg) + rho_i * kg * k * k)
        c = kg * k * k * ei * k * k
        return math.sqrt((-b - math.sqrt(b * b - 4 * a * c)) / (2 * a)) / (2 * math.pi)

    assert (round(exact(1), 2), round(exact(3), 1)) == (101.25, quoted("rotor_builder", "890.3"))
    thirds = []
    for n in (1, 2, 3, 6):
        mesh = rb.pinned_ends(rb.Rotor(rb.uniform(1.0, 0.05, 4, n)))
        f = rb.modes(rb.assemble(mesh), 0.0).hz
        thirds.append(round(f[4], 1))
        assert f[4] > exact(3) and f[0] > exact(1) - 1e-6
        if n == 1:
            assert abs(f[0] - exact(1)) < 0.045
    assert thirds == [
        quoted("rotor_builder", "912.7"),
        quoted("rotor_builder", "893.2"),
        891.3,
        quoted("rotor_builder", "890.5"),
    ]
    assert round(100 * (hz[4] / exact(3) - 1), 2) == quoted("rotor_builder", "0.12 %")


def test_the_worked_examples_hand_and_the_live_run():
    """The shaft alone's modes table (Things to try 1) and the hand's pull at midspan; how the live run holds the
    speed's terms and remakes an oil-filmed rotor's basis."""
    from vib_tutorial.course.rotor_builder_trials import TRIALS
    from vib_tutorial.view_models import live_builder
    from vib_tutorial.view_models import rotor_builder as v

    opening = TRIALS[0].with_(start=v.Start.REST)  # the shaft alone
    rows = v.mode_rows(opening.rotor, 0.0)
    assert float(rows[0][1]) == quoted("rotor_builder", "101.3")  # the table's text
    run = v.live(opening)
    assert run is not None
    node = opening.rotor.node_at(0.5)
    pull = v.hand_force(run, node, 50e-6)
    assert round(pull.imag, 1) == quoted("rotor_builder", "153.8")
    s = opening.rotor.sections[0]
    mat = s.material
    bending = 48 * mat.E * s.inertia  # L = 1 m
    shear = 1 / (4 * s.kappa * mat.G * s.area)
    assert round(bending / 1e6, 3) == quoted("rotor_builder", "3.093")
    k = 1 / (1 / bending + shear)
    assert round(k / 1e6, 3) == quoted("rotor_builder", "3.076") == round(1 / v.flexibility(run, node) / 1e6, 3)
    assert 100 * live_builder.SPEED_STEP == quoted("rotor_builder", "1 %")
    assert 100 * live_builder.BASIS_SPAN == quoted("rotor_builder", "25 %")


def test_the_worked_example_on_the_opening_rotor():
    """The rotor the page opens on: its disk, its critical speed by Jeffcott's estimate and by the page, the steady
    unbalance response at and far above it, and the run up at 500 rpm/s (its peak, and where it settles)."""
    import numpy as np

    from vib_tutorial.core import rotor_builder as rb
    from vib_tutorial.core.rotor_builder_sweep import sweep, unbalance_response
    from vib_tutorial.course.rotor_builder_trials import OPENING, OPENING_UNBALANCE
    from vib_tutorial.view_models import rotor_builder as v

    rotor = OPENING.rotor
    disc = rotor.discs[0]
    b = rotor.bearings[0]
    assert (OPENING.rpm, OPENING.ramp, OPENING.start, disc.z, disc.diameter, disc.thickness) == (
        6000.0,
        500.0,
        v.Start.REST,
        0.5,
        0.3,
        0.04,
    )
    assert (b.kxx, b.kyy, b.cxx, b.cyy) == (2e7, 2e7, 1e4, 1e4) and OPENING_UNBALANCE == disc.unbalance == 180e-6
    assert round(disc.mass, 2) == quoted("rotor_builder", "22.20")
    assert v.summary(rotor, 0.0).startswith("4 sections, 1 disk, 2 bearings, 0 seals: 13 nodes, 52 DOFs, 37.61 kg")
    quoted("rotor_builder", "37.61")
    rows = v.mode_rows(rotor, 0.0)
    assert float(rows[0][1]) == float(rows[1][1]) == quoted("rotor_builder", "49.11")
    assert float(rows[0][2].removesuffix(" %")) == quoted("rotor_builder", "0.623 %")
    asm = rb.assemble(rotor)
    zeta = float(rb.modes(asm, 0.0).zeta[0])
    # Jeffcott's estimate: the shaft at midspan in series with the two springs side by side; the disk and 17/35
    # of the shaft
    s = rotor.sections[0]
    mat = s.material
    shaft = 1 / (1 / (48 * mat.E * s.inertia) + 1 / (4 * s.kappa * mat.G * s.area))
    assert round(shaft / 1e6, 3) == quoted("rotor_builder", "3.076")
    k = 1 / (1 / shaft + 1 / (b.kxx + b.kxx))
    assert round(k / 1e6, 3) == quoted("rotor_builder", "2.856")
    share = 17 / 35 * mat.rho * s.area * rotor.length
    m = disc.mass + share
    assert round(share, 2) == quoted("rotor_builder", "7.49") and round(m, 2) == quoted("rotor_builder", "29.68")
    f = math.sqrt(k / m) / (2 * math.pi)
    assert round(f, 2) == quoted("rotor_builder", "49.37") and round(60 * f) == 2962
    critical = next(c.rpm for c in sweep(asm, OPENING.top_rpm).criticals if c.forward)
    assert round(critical) == 2948
    # the steady response: its peak, and far above
    curve = v.steady(rotor, OPENING.top_rpm)  # the Response tab's own speeds
    assert not isinstance(curve, str)
    rpm, Q = curve
    node = rotor.node_at(0.5)
    size = v.orbit(Q[1:], node)
    rpm = rpm[1:]
    assert round(OPENING_UNBALANCE / (2 * zeta * m) * 1e6) == 486
    assert (
        round(float(size.max()) * 1e6, 1) == quoted("rotor_builder", "480.3")
        and round(float(rpm[np.argmax(size)])) == 2948
    )
    assert round(OPENING_UNBALANCE / m * 1e6, 2) == quoted("rotor_builder", "6.06")
    r = 6000.0 / critical
    assert round(r, 2) == quoted("rotor_builder", "2.04")
    assert round(OPENING_UNBALANCE / m * r * r / (r * r - 1) * 1e6, 2) == quoted("rotor_builder", "7.99")
    at_speed = float(v.orbit(unbalance_response(asm, np.array([6000.0])), node)[0])
    assert round(at_speed * 1e6, 2) == quoted("rotor_builder", "7.88")
    # the run up: too fast to reach the steady peak
    ramp = OPENING.ramp * 2 * math.pi / 60
    wc = critical * 2 * math.pi / 60
    assert round(ramp, 2) == quoted("rotor_builder", "52.36")
    assert round(1 / (zeta * wc), 2) == quoted("rotor_builder", "0.52") and round(2 * zeta * wc / ramp, 2) == quoted(
        "rotor_builder", "0.07"
    )
    run = v.live(OPENING)
    assert run is not None
    peak, at = 0.0, 0.0
    while run.t < 20.0:
        run.advance(0.01)
        swing = math.hypot(run.q[4 * node], run.q[4 * node + 2])
        if swing > peak:
            peak, at = swing, run.rpm
    assert round(peak * 1e6) == 250 and round(at) == 3075 and not run.tripped
    assert v.recent_reach(run) == pytest.approx(at_speed, rel=0.01)  # settled on the steady curve
