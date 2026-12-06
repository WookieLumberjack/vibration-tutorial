"""The Continuous systems page's live run (`view_models/live_continuum.py`): plucked, tapped and shaken alike,
changed as it runs, and the dispersion points it lands."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core import continuum_bodies as cb
from vib_tutorial.core.beams_plates import Plate, Theory
from vib_tutorial.core.continuum import PRESETS, Continuum, End, Kind, Scheme, dispersion, string_dispersion
from vib_tutorial.core.continuum_bodies import MeshSpec
from vib_tutorial.view_models.live_continuum import TAP_WIDTH, Drive, LiveContinuum, Setup, pace

STRING = Continuum(Kind.STRING, 1.0, End.FIXED, End.FIXED, tension=100.0, line_density=0.01)
FRAME = 1 / 60


def run_until_landed(live: LiveContinuum, most: int = 20000) -> None:
    step = pace(live.setup) * FRAME
    for _ in range(most):
        live.advance(step)
        if all(w.landed for w in live.windows.values()):
            return
    raise AssertionError("no point landed")


def pluck(live: LiveContinuum, at: float = 0.3, value: float = 0.004) -> None:
    assert live.hold(at, value)
    live.let_go()


def test_a_pluck_starts_both_bodies_from_the_held_shape_at_rest():
    live = LiveContinuum(Setup(STRING, MeshSpec(10), damping=0.0))
    assert live.hold(0.3, 0.004)
    t = live.t
    live.advance(0.01)
    assert live.t == t, "the clock stops while it's held"
    x, u = live.continuum_shape()
    assert np.interp(0.3, x, u) == pytest.approx(0.004, rel=2e-3)
    nodes, w = live.mesh_shape()
    np.testing.assert_allclose(w, np.interp(nodes, x, u), atol=2e-5)
    live.let_go()
    assert np.max(np.abs(live.continuum_fields()[1])) < 0.02 * 0.004 * STRING.speed  # at rest (but the kink)
    live.advance(2 * STRING.length / STRING.speed)  # a period
    assert np.max(np.abs(live.continuum_shape()[1] - u)) < 0.005 * 0.004
    assert np.max(np.abs(live.mesh_shape()[1] - w)) > 1e-4, "the mesh's isn't quite the string's period"


def test_a_point_held_still_cant_be_plucked():
    live = LiveContinuum(Setup(STRING, MeshSpec(10)))
    assert not live.hold(0.0, 0.004) and live.held is None


def test_a_tap_sends_two_fronts_out_leaving_the_string_lifted_between():
    """d'Alembert: a speed given to a stretch spreads at c both ways, a plateau ∫v dx / 2c high between."""
    live = LiveContinuum(Setup(STRING, MeshSpec(40), damping=0.0))
    live.tap(0.5, 1.0)
    assert np.max(live.continuum_fields()[1]) == pytest.approx(1.0, rel=1e-2)
    live.advance(0.25 * STRING.length / STRING.speed)
    x, u = live.continuum_shape()
    plateau = 0.5 * TAP_WIDTH * STRING.length / (2 * STRING.speed)  # a raised cosine's area is half its width
    assert np.interp(0.5, x, u) == pytest.approx(plateau, rel=1e-2)
    assert np.max(np.abs(u[np.abs(x - 0.5) > 0.25 + TAP_WIDTH])) < 0.02 * plateau


def test_a_heavier_string_keeps_its_momentum_and_a_tauter_one_its_shape():
    live = LiveContinuum(Setup(STRING, MeshSpec(20)))
    pluck(live)
    live.advance(0.003)
    u, v = live.continuum_fields()
    live.set_setup(live.setup.with_(medium=STRING.with_(line_density=0.02)))
    u2, v2 = live.continuum_fields()
    np.testing.assert_allclose(u2, u, atol=2e-5)
    np.testing.assert_allclose(v2, v / 2, atol=0.02 * np.max(np.abs(v)))
    live.set_setup(live.setup.with_(medium=live.setup.medium.with_(tension=300.0)))
    np.testing.assert_allclose(live.continuum_fields()[0], u, atol=2e-5)
    assert live.edits and live.edits[-1] == live.t


def test_a_longer_string_keeps_its_shape_stretched():
    live = LiveContinuum(Setup(STRING, MeshSpec(20)))
    pluck(live)
    live.advance(0.002)
    _, u = live.continuum_shape()
    live.set_setup(live.setup.with_(medium=STRING.with_(length=1.5)))
    x2, u2 = live.continuum_shape()
    assert x2[-1] == pytest.approx(1.5)
    np.testing.assert_allclose(u2, u, atol=2e-5)


def test_a_new_mesh_leaves_the_continuums_motion_alone():
    live = LiveContinuum(Setup(STRING, MeshSpec(20)))
    pluck(live)
    live.advance(0.002)
    body = live.continuum
    live.set_setup(live.setup.with_(mesh=MeshSpec(8, Scheme.CONSISTENT)))
    assert live.continuum is body
    nodes, w = live.mesh_shape()
    assert nodes.size == 9 and np.max(np.abs(w)) > 0


def test_a_newly_held_end_pins_the_shape_and_a_new_kind_starts_at_rest():
    live = LiveContinuum(Setup(STRING.with_(right=End.FREE), MeshSpec(20)))
    pluck(live, 0.6)
    live.advance(0.002)
    live.set_setup(live.setup.with_(medium=STRING))
    assert abs(live.continuum_shape()[1][-1]) < 1e-12 and abs(live.mesh_shape()[1][-1]) < 1e-12
    live.set_setup(Setup(PRESETS[2].continuum, MeshSpec(8)))
    assert np.max(np.abs(live.continuum_fields()[0])) == 0.0


def test_a_new_drive_frequency_joins_on_without_a_jump():
    live = LiveContinuum(Setup(STRING, MeshSpec(20)), Drive(1e-3, 180.0))
    live.advance(0.0123)
    u, v = live.continuum_fields()
    x, _ = live.mesh_fields()
    live.set_drive(Drive(1e-3, 260.0))
    u2, v2 = live.continuum_fields()
    np.testing.assert_allclose(u2, u, atol=2e-6)
    assert np.max(np.abs(v2[5:-5] - v[5:-5])) < 0.01 * np.max(np.abs(v))  # the medium's speed, not the end's
    np.testing.assert_allclose(live.mesh_fields()[0], x, atol=1e-12)


def test_the_shaken_end_moves_with_the_drive():
    live = LiveContinuum(Setup(STRING, MeshSpec(20)), Drive(1e-3, 180.0))
    live.advance(0.0071)
    expected = 1e-3 * math.sin(cb.TWO_PI * 180.0 * 0.0071)
    assert live.continuum_shape()[1][0] == pytest.approx(expected, abs=1e-9)
    assert live.mesh_shape()[1][0] == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize(("matched", "f"), [(False, 333.0), (True, 180.0), (False, 700.0)])
def test_driving_a_string_lands_its_points_on_the_dispersion_curves(matched, f):
    live = LiveContinuum(Setup(STRING, MeshSpec(20, matched=matched), damping=0.03), Drive(1e-3, f))
    run_until_landed(live)
    omega = cb.TWO_PI * f
    (cont,) = live.recorder.current(live.setup.key(), "continuum")
    (mesh,) = live.recorder.current(live.setup.key(), "mesh")
    assert cont.travels and cont.kappa == pytest.approx(omega / STRING.speed, rel=4e-3)
    h = STRING.length / 20
    if omega > string_dispersion(STRING, h, Scheme.LUMPED, math.pi / h):
        assert not mesh.travels and mesh.kappa == pytest.approx(math.pi / h)
    else:
        grid = np.linspace(1e-6, math.pi / h, 100001)
        expected = grid[np.argmin(np.abs(string_dispersion(STRING, h, Scheme.LUMPED, grid) - omega))]
        assert mesh.travels and mesh.kappa == pytest.approx(expected, rel=4e-3)


def test_a_consistent_beam_mesh_past_its_first_branch_lands_on_the_second():
    beam = PRESETS[4].continuum
    setup = Setup(beam, MeshSpec(6, Scheme.CONSISTENT), damping=0.03)
    h = beam.length / 6
    folded = 0.5 * math.pi / h  # the second branch at 2π/h − κ = 1.5π/h
    omega = float(dispersion(beam, h, Scheme.CONSISTENT, np.array([folded]))[0, 1])
    live = LiveContinuum(setup, Drive(1e-4, omega / cb.TWO_PI))
    run_until_landed(live)
    (mesh,) = live.recorder.current(setup.key(), "mesh")
    assert mesh.travels and mesh.kappa == pytest.approx(2 * math.pi / h - folded, rel=1e-2)


def test_two_masses_a_cell_land_a_point_in_the_gap_that_doesnt_travel():
    setup = Setup(STRING, MeshSpec(40, cell_ratio=3.0), damping=0.03)
    h = STRING.length / 40
    lower, upper = cb.diatomic_dispersion(STRING, h, 3.0, np.array([math.pi / (2 * h)]))[0]
    live = LiveContinuum(setup, Drive(1e-3, 0.5 * (lower + upper) / cb.TWO_PI))
    run_until_landed(live)
    (mesh,) = live.recorder.current(setup.key(), "mesh")
    (cont,) = live.recorder.current(setup.key(), "continuum")
    assert not mesh.travels and cont.travels


def test_a_point_landed_stays_when_the_setup_changes_and_a_new_one_lands_beside_it():
    live = LiveContinuum(Setup(STRING, MeshSpec(20, matched=True)), Drive(1e-3, 180.0))
    run_until_landed(live)
    key = live.setup.key()
    live.set_setup(live.setup.with_(mesh=MeshSpec(10, matched=True)))
    assert len(live.recorder.earlier(live.setup.key())) == 2 and not live.recorder.current(live.setup.key())
    live.set_setup(live.setup.with_(mesh=MeshSpec(20, matched=True), damping=0.05))
    assert live.setup.key() == key, "the damping doesn't change where a point lands"


def test_a_plate_is_held_tapped_and_pushed():
    plate = Plate(0.6, 0.4, 0.003)
    live = LiveContinuum(Setup(plate))
    assert live.mesh is None and live.plate_shape().shape == live.grid.shape
    assert live.hold((0.2, 0.1), 0.002)
    i, j = int(np.argmin(np.abs(live.grid.y - 0.1))), int(np.argmin(np.abs(live.grid.x - 0.2)))
    assert live.plate_shape()[i, j] == pytest.approx(0.002, rel=1e-9)  # (deepest nearer the middle)
    live.let_go()
    live.tap((0.4, 0.3), 0.5)
    live.set_drive(Drive(1e-4, 30.0))
    live.advance(0.05)
    assert np.all(np.isfinite(live.plate_shape())) and live.windows["mesh"].t == []
    live.set_drive(Drive())
    before = live.plate_shape()
    live.set_setup(live.setup.with_(medium=Plate(0.9, 0.4, 0.003)))  # longer: the shape stretched
    after = live.plate_shape()
    assert after.shape[0] < before.shape[0]  # as many points along the longer side, fewer across
    assert np.max(np.abs(after)) == pytest.approx(np.max(np.abs(before)), rel=0.05)
    circle = LiveContinuum(Setup(Plate(0.3, 0.3, 0.003, circular=True)))
    circle.tap((0.05, 0.0), 0.5)
    shape = circle.plate_shape()
    assert np.isnan(shape[0, 0]) and np.isfinite(shape[shape.shape[0] // 2, shape.shape[1] // 2])


def test_a_thick_beams_frequencies_are_timoshenkos():
    beam = Continuum(Kind.BEAM, 0.5, End.PINNED, End.PINNED, width=0.05, depth=0.08)
    thin = LiveContinuum(Setup(beam, MeshSpec(10)))
    thick = LiveContinuum(Setup(beam, MeshSpec(10), theory=Theory.TIMOSHENKO))
    assert thick.continuum.omega[0] < thin.continuum.omega[0]
    assert pace(thick.setup) > pace(thin.setup)


@pytest.mark.parametrize(
    "bad",
    [
        dict(medium=PRESETS[2].continuum, mesh=MeshSpec(8, matched=True)),
        dict(medium=STRING, mesh=MeshSpec(8, Scheme.CONSISTENT, cell_ratio=2.0)),
        dict(medium=STRING, mesh=MeshSpec(8, cell_ratio=2.0, matched=True)),
        dict(medium=STRING, damping=1.2),
    ],
)
def test_a_setup_the_page_cant_run_is_refused(bad):
    with pytest.raises(ValueError):
        Setup(**bad)


def test_a_pushed_free_end_on_a_matched_string_moves_by_the_drives_amplitude():
    """A free end pushed by ZΩY cos θ on a string that takes every wave away moves as Y sin θ; the waveguide and a
    fine mesh agree."""
    c = STRING.with_(left=End.FREE)
    live = LiveContinuum(Setup(c, MeshSpec(200, matched=True)), Drive(1e-3, 50.0))
    for _ in range(405):
        live.advance(0.001)
    x, u = live.continuum_shape()
    nodes, w = live.mesh_shape()
    expected = 1e-3 * math.sin(cb.TWO_PI * 50.0 * live.t)
    assert u[0] == pytest.approx(expected, abs=2e-6) and w[0] == pytest.approx(expected, abs=2e-6)
    np.testing.assert_allclose(np.interp(nodes, x, u), w, atol=1e-6)


@pytest.mark.parametrize(
    "left, right, matched, joint", [(End.FIXED, End.FREE, True, None), (End.FIXED, End.FREE, True, 0.5),
                                    (End.FIXED, End.FIXED, False, 0.5), (End.FREE, End.FIXED, False, 0.5)],
)  # fmt: skip
@pytest.mark.parametrize("at", [0.2, 0.7])
def test_a_tap_on_a_waveguide_sends_out_only_its_own_fronts(left, right, matched, joint, at):
    """A still stretch's waves (r = K, l = −K) are passed on unchanged by every end and the joint only when K
    goes as 1/Z and suits the ends (`Waveguide.start`): else a matched end, a joint or a free end would send out
    a front of its own. The waveguide and a fine mesh tapped alike agree, front for front."""
    c = STRING.with_(left=left, right=right)
    live = LiveContinuum(Setup(c, MeshSpec(400, matched=matched, joint_at=joint, joint_ratio=2.0), damping=0.0))
    live.tap(at, 1.0)
    plateau = 0.5 * TAP_WIDTH * 1.0 / (2 * c.speed / 2.0)  # ∫v/2c on the slower, heavier side: the largest
    for t in (0.0, 0.002, 0.004, 0.012, 0.03):
        while live.t < t - 1e-12:
            live.advance(min(0.001, t - live.t))
        x, u = live.continuum_shape()
        nodes, w = live.mesh_shape()
        assert np.max(np.abs(np.interp(nodes, x, u) - w)) < 0.15 * plateau, t
