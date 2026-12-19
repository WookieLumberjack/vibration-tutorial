"""The Rotor builder's live run (`view_models/live_builder.py`, #478 Phase 5): the built rotor stepped exactly, spun
up, pushed, tapped and changed as it runs."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vib_tutorial.core.rotor_builder import RPM, assemble, modes
from vib_tutorial.core.rotor_builder_sweep import orbit, unbalance_response
from vib_tutorial.course.rotor_builder_trials import COMPRESSOR, FILMS, MAGNETS, OVERHUNG, UNIFORM
from vib_tutorial.view_models.live_builder import TRIP, LiveBuilder


def unbalanced(rotor, u=1e-4):
    return dataclasses.replace(rotor, discs=tuple(dataclasses.replace(d, unbalance=u) for d in rotor.discs))


def at_speed(rotor, rpm, seconds):
    live = LiveBuilder(rotor, rpm)
    live.omega = live.target  # already at speed: no run-up
    live.advance(seconds)
    return live


def whirl(live, node, seconds):
    t, y = live.record.window(seconds)
    n = live.rotor.points
    return t, y[:, 2 + node] + 1j * y[:, 2 + n + node]


@pytest.mark.parametrize("rotor", [OVERHUNG, COMPRESSOR], ids=["overhung", "compressor"])
def test_held_at_a_speed_it_settles_on_the_steady_unbalance_response(rotor):
    rotor = unbalanced(rotor)
    live = at_speed(rotor, 3000.0, 6.0)
    for d in rotor.discs:
        node = rotor.node_at(d.z)
        theory = orbit(unbalance_response(assemble(rotor), np.array([3000.0])), node)[0]
        _, z = whirl(live, node, 0.1)
        assert np.abs(z).max() == pytest.approx(theory, rel=5e-3)  # the reduced basis's error


def test_on_oil_films_and_magnets_it_settles_too():
    for rotor in (unbalanced(FILMS), unbalanced(MAGNETS)):
        live = at_speed(rotor, 3000.0, 6.0)
        node = rotor.node_at(rotor.discs[0].z)
        theory = orbit(unbalance_response(assemble(rotor), np.array([3000.0])), node)[0]
        _, z = whirl(live, node, 0.1)
        assert np.abs(z).max() == pytest.approx(theory, rel=0.02)


def test_a_tap_rings_at_the_whirl_modes():
    live = at_speed(OVERHUNG, 3000.0, 0.0)
    node = OVERHUNG.node_at(OVERHUNG.discs[0].z)
    live.tap(node, -0.05j)
    live.advance(2.0)
    t, z = whirl(live, node, 2.0)
    f = np.fft.fftfreq(z.size, t[1] - t[0])
    spectrum = np.abs(np.fft.fft(z * np.hanning(z.size)))
    m = modes(assemble(OVERHUNG), 3000.0 * RPM)
    forward = m.hz[(m.whirl > 0.5)][0]
    backward = m.hz[(m.whirl < -0.5)][0]
    spectrum[np.abs(f - 50.0) < 2.0] = 0.0  # the disk's own unbalance, at 1X
    peaks = f[np.argsort(spectrum)[::-1][:6]]
    assert np.abs(peaks - forward).min() < 1.0 and np.abs(peaks + backward).min() < 1.0
    assert forward > backward  # the gyroscopic split: forward up, backward down


def test_undamped_it_keeps_its_energy_and_a_live_stiffening_is_booked():
    live = at_speed(UNIFORM, 0.0, 0.0)
    live.tap(2, -0.01j)
    e0 = live.energy()
    live.advance(0.5)
    assert live.energy() == pytest.approx(e0, rel=1e-6)
    stiffer = dataclasses.replace(
        UNIFORM, sections=tuple(dataclasses.replace(s, outer=1.1 * s.outer) for s in UNIFORM.sections)
    )
    before = live.energy()
    q = live.q.copy()
    assert live.set_rotor(stiffer)
    assert np.allclose(live.q, q, atol=1e-9 * np.abs(q).max())  # every DOF keeps its displacement
    assert live.jumps[-1].energy == pytest.approx(live.energy() - before)
    assert live.sweeps[0].stale and not live.sweeps[-1].stale


def test_a_heavier_disk_keeps_the_momentum():
    rotor = unbalanced(OVERHUNG)
    live = at_speed(rotor, 3000.0, 0.5)
    momentum = live.assembly.M @ live.qdot
    heavier = dataclasses.replace(rotor, discs=(dataclasses.replace(rotor.discs[0], mass=2 * rotor.discs[0].mass),))
    assert live.set_rotor(heavier)
    assert np.allclose(live.assembly.M @ live.qdot, momentum, atol=1e-9 * np.abs(momentum).max())


def test_a_mesh_change_stops_the_run():
    rotor = unbalanced(OVERHUNG)
    live = at_speed(rotor, 3000.0, 0.5)
    moved = dataclasses.replace(rotor, discs=(dataclasses.replace(rotor.discs[0], z=0.7),))
    assert not live.set_rotor(moved)
    assert live.t == 0.0 and not np.any(live.z) and live.omega == 0.0 and live.rpm == 0.0
    assert live.target == pytest.approx(3000.0 * RPM)


def test_the_forces_add_up_to_the_rotors_momentum():
    rotor = unbalanced(OVERHUNG)
    live = at_speed(rotor, 3000.0, 0.3)
    live.push(2, 5.0 + 3.0j)
    live.advance(0.01)
    a = live.acceleration()
    total = live.assembly.M @ a
    mx, my = total[0::4].sum(), total[2::4].sum()  # every node's translations: the rotor's m a
    disk = live.part_forces(("disc", 0))
    pushes = live.bearing_forces().sum() + disk["unbalance"] + (5.0 + 3.0j)
    assert complex(mx, my) == pytest.approx(pushes, rel=1e-2, abs=1e-3)  # the reduced basis's error
    assert disk["shaft"] + disk["unbalance"] + disk["hand"] == pytest.approx(disk["net"])
    assert live.held
    live.push(2, 0)
    assert not live.held


def test_a_run_up_builds_the_bode_points_on_the_steady_curve():
    rotor = unbalanced(OVERHUNG)
    live = LiveBuilder(rotor, 2000.0)
    live.set_ramp(100.0)
    live.advance(21.0)
    s = live.sweeps[-1].tracked
    speed, vectors, _ = s.arrays()
    assert vectors.shape[1] == live.assembly.n // 4  # every node
    node = rotor.node_at(rotor.discs[0].z)
    pick = (speed / RPM > 800) & (speed / RPM < 1800)
    rpm = speed[pick] / RPM
    steady = orbit(unbalance_response(assemble(rotor), rpm), node)
    measured = (
        np.abs(vectors[pick, node, 0] + 1j * vectors[pick, node, 1])
        + np.abs(vectors[pick, node, 0] - 1j * vectors[pick, node, 1])
    ) / 2
    assert np.median(np.abs(measured / steady - 1)) < 0.05


def test_swinging_a_mode_whirls_at_its_frequency():
    live = at_speed(OVERHUNG, 3000.0, 0.0)
    assert live.swing(0, 1e-4)
    node = OVERHUNG.node_at(OVERHUNG.discs[0].z)
    live.advance(1.0)
    t, z = whirl(live, node, 1.0)
    f = np.fft.fftfreq(z.size, t[1] - t[0])
    m = modes(assemble(OVERHUNG), 3000.0 * RPM)
    peak = f[np.argmax(np.abs(np.fft.fft(z * np.hanning(z.size))))]
    assert abs(abs(peak) - m.hz[0]) < 1.5
    assert not live.swing(999, 1e-4)


def test_the_trip():
    rotor = unbalanced(OVERHUNG, 0.5)  # a huge unbalance
    live = at_speed(rotor, 3000.0, 5.0)
    assert live.tripped and live.advance(0.1) == 0
    _, z = whirl(live, rotor.node_at(rotor.discs[0].z), 0.01)
    assert np.abs(z).max() > TRIP


def test_the_moments_and_bearing_forces_have_a_row_each():
    live = at_speed(unbalanced(OVERHUNG), 3000.0, 0.5)
    n_elements = sum(1 for p in live.assembly.parts if p.owner[0] == "section")
    assert live.moments().shape == (n_elements, 2) and live.moments().max() > 0
    assert live.bearing_forces().shape == (2,)


def test_a_pedestal_rides_with_the_run_and_its_forces_add_up():
    """On pedestals the run settles on the steady response, at the disk and at a pedestal (its orbit recorded
    after the nodes'), and a pedestal cut free has the bearing's push and its support's adding to its m a."""
    from vib_tutorial.core.rotor_builder import Pedestal

    ped = Pedestal(mx=60.0, my=90.0, kx=8e6, ky=2e7, cx=4e3, cy=4e3)
    rotor = unbalanced(
        dataclasses.replace(OVERHUNG, bearings=tuple(dataclasses.replace(b, pedestal=ped) for b in OVERHUNG.bearings))
    )
    live = at_speed(rotor, 3000.0, 6.0)
    Q = unbalance_response(assemble(rotor), np.array([3000.0]))
    node = rotor.node_at(rotor.discs[0].z)
    _, z = whirl(live, node, 0.1)
    assert np.abs(z).max() == pytest.approx(orbit(Q, node)[0], rel=0.03)
    p = rotor.pedestal_dof(0)
    assert p is not None
    _, y = live.record.window(0.1)
    n = rotor.points
    k = rotor.nodes.size  # the first pedestal's point
    steady = 0.5 * (abs(Q[0, p] + 1j * Q[0, p + 1]) + abs(Q[0, p] - 1j * Q[0, p + 1]))
    assert np.hypot(y[:, 2 + k], y[:, 2 + n + k]).max() == pytest.approx(steady, rel=0.03)
    f = live.part_forces(("pedestal", 0))
    assert f["bearing"] + f["spring"] + f["damper"] == pytest.approx(f["net"], rel=1e-3)  # the basis's error
    assert f["bearing"] == pytest.approx(-live.part_forces(("bearing", 0))["net"])
    assert abs(f["bearing"]) > 0
