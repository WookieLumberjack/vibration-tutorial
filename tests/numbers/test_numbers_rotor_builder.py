"""The numbers `theory/rotor_builder.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import pytest
from notes_quoting import quoted


def test_rotor_builder_worked_example():
    """Rotor builder's worked example (the opening shaft) and its mesh convergence."""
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
    """The opening shaft's modes table and the hand's pull at midspan; how the live run holds the speed's terms and
    remakes an oil-filmed rotor's basis."""
    from vib_tutorial.course.rotor_builder_trials import TRIALS
    from vib_tutorial.view_models import live_builder
    from vib_tutorial.view_models import rotor_builder as v

    opening = TRIALS[0].with_(start=v.Start.REST)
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
