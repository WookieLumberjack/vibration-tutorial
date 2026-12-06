"""The Frame builder's live run (`view_models/live_frame.py`): exact steps, the hand, the hammer, the shaker, and
what an edit as it runs keeps."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vib_tutorial.core.frame import (
    STEEL,
    Element,
    Frame,
    Kind,
    Node,
    Support,
    assemble,
    cantilever,
    member_forces,
    modes,
    portal,
    storeys,
    warren,
)
from vib_tutorial.core.frame_response import Load, LoadKind, exact_model, response
from vib_tutorial.view_models.live_frame import (
    SAMPLES_A_PERIOD,
    SHOW_HZ,
    Drive,
    LiveFrame,
    layout_changed,
    pace,
)

FRAMES = {
    "cantilever": cantilever(1.0, 4),
    "lumped portal": dataclasses.replace(portal(parts=2), lumped=True),  # its turns condensed out
    "damped stories": dataclasses.replace(storeys(), zeta=0.02).with_element(
        Element(Kind.DAMPER, 2, None, value=2000.0, anchor=(-0.5, 1.0))
    ),
    "truss": warren(),
}


def run_for(live: LiveFrame, steps: int) -> None:
    live.advance(steps * live.step_size())


def tip(frame: Frame) -> int:
    """The last node free to move (a portal's: its girder's right end)."""
    return max(i for i, n in enumerate(frame.nodes) if n.support is Support.FREE)


@pytest.mark.parametrize("name", FRAMES)
def test_a_tap_steps_as_the_impulse_response(name):
    frame = FRAMES[name]
    live = LiveFrame(frame)
    node = tip(frame) if name != "truss" else 6
    live.tap(node, (0.0, 0.5))
    n = 300
    run_for(live, n)
    t, y = live.records.window(1e9)
    assert t.size == n
    a = assemble(frame)
    model = exact_model(frame, a, modes(frame, a))
    expect = response(model, Load(node, 1, LoadKind.IMPULSE, 0.5), np.concatenate([[0.0], t]))[1:]
    q = y[:, : frame.n_dof]
    assert np.max(np.abs(q - expect)) <= 1e-9 * np.max(np.abs(expect))


def test_a_drive_steps_as_the_harmonic_response_and_its_phase_runs_on():
    frame = dataclasses.replace(cantilever(1.0, 4), zeta=0.01)
    drive = Drive(tip(frame), 1, 50.0, 30.0)
    live = LiveFrame(frame, drive)
    n = 500
    run_for(live, n)
    t, y = live.records.window(1e9)
    a = assemble(frame)
    model = exact_model(frame, a, modes(frame, a))
    load = Load(drive.node, drive.dof, LoadKind.HARMONIC, drive.force, drive.hz)
    expect = response(model, load, np.concatenate([[0.0], t]))[1:]
    assert np.allclose(y[:, : frame.n_dof], expect, atol=1e-9 * np.abs(expect).max())
    assert np.isclose(np.sin(live.theta), np.sin(2 * np.pi * drive.hz * live.t), atol=1e-9)
    # a new frequency joins on: the phase is kept, and the motion has no jump
    q0 = live.displacements()
    theta = live.theta
    live.set_drive(dataclasses.replace(drive, hz=45.0))
    assert live.theta == theta
    assert np.array_equal(live.displacements(), q0)


@pytest.mark.parametrize("name", ["cantilever", "lumped portal", "truss"])
def test_undamped_the_energy_a_tap_gives_is_kept(name):
    frame = FRAMES[name]
    live = LiveFrame(frame)
    live.tap(tip(frame) if name != "truss" else 6, (0.3, -0.4))
    given = live.jumps[-1].energy
    assert given > 0 and live.jumps[-1].cause == "tap"
    run_for(live, 2000)
    _, y = live.records.window(1e9)
    total = y[:, -2] + y[:, -1]
    assert np.allclose(total, given, rtol=1e-8)
    assert y[:, -1].max() > 0.5 * given  # it does swap into strain energy


def test_the_hand_holds_the_static_shape_and_the_frame_answers_it():
    """A one-beam cantilever held at its tip: δ = PL³/3EI, the root moment PL, the reactions balancing the hand."""
    frame = cantilever(1.0, 1)
    live = LiveFrame(frame)
    d = 0.002
    assert live.hold(1, (0.0, d))
    q = live.displacements()
    E, I = STEEL.E, frame.elements[0].section.inertia
    P = 3 * E * I * d  # L = 1
    assert q[3] == 0.0 and q[4] == d
    assert np.isclose(q[5], 1.5 * d)  # the slope PL²/2EI
    N, M1, M2 = live.member_forces()[0]
    assert abs(N) < 1e-6 and np.isclose(M1, P) and abs(M2) < 1e-6 * P
    r = live.reactions()
    assert np.isclose(r[1], -P) and np.isclose(r[2], -P) and r[0] == 0.0
    assert live.advance(1.0) == 0  # the clock stops while held
    live.let_go()
    assert live.jumps[-1].cause == "pluck"
    assert np.isclose(live.jumps[-1].energy, 0.5 * P * d)
    run_for(live, 10)
    assert live.displacements()[4] < d  # it swings back


def test_a_mechanism_the_hand_doesnt_stop_stays_put():
    """A square of bars on two pins sways freely: held at one top corner, the other follows the sway, no
    further."""
    frame = Frame(
        (Node(0.0, 0.0, Support.PINNED), Node(1.0, 0.0, Support.PINNED), Node(1.0, 1.0), Node(0.0, 1.0)),
        tuple(Element(Kind.BAR, i, j) for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))),
    )
    live = LiveFrame(frame)
    assert live.hold(2, (0.01, 0.0))
    q = live.displacements()
    assert np.isfinite(q).all() and np.isclose(q[9], 0.01)  # node 3 sways with it


def test_a_supported_node_cant_be_held():
    live = LiveFrame(cantilever(1.0, 2))
    assert not live.hold(0, (0.0, 0.01))
    assert live.held is None


def test_member_forces_of_a_truss_under_its_own_static_load():
    """A two-bar truss's members carry the hand's force: the free node's equilibrium."""
    frame = Frame(
        (Node(0.0, 0.0, Support.PINNED), Node(2.0, 0.0, Support.PINNED), Node(1.0, 1.0)),
        (Element(Kind.BAR, 0, 2), Element(Kind.BAR, 1, 2)),
    )
    a = assemble(frame)
    q = np.zeros(frame.n_dof)
    q[7] = -1e-4  # the apex pushed down
    forces = member_forces(a, q)
    N = forces[:, 0]
    assert N[0] < 0 and np.isclose(N[0], N[1])  # both in compression, alike
    assert np.all(forces[:, 1:] == 0.0)  # bars carry no moment
    P = (a.K @ q)[7]  # what holds the apex there
    assert np.isclose(-2 * N[0] / np.sqrt(2), -P)


def test_an_edit_that_keeps_the_layout_carries_on():
    frame = cantilever(1.0, 4).with_element(Element(Kind.MASS, 4, value=1.0))
    live = LiveFrame(frame)
    live.tap(4, (0.0, 1.0))
    run_for(live, 37)
    q, v, _ = live.fields()
    p = live.assembly.M @ v
    heavier = frame.replace_element(4, Element(Kind.MASS, 4, value=3.0))
    assert live.set_frame(heavier)
    q2, v2, _ = live.fields()
    assert np.allclose(q2, q)  # the shape kept
    assert np.isclose((live.assembly.M @ v2)[13], p[13])  # the tip's momentum kept
    assert live.jumps[-1].cause == "edit" and live.jumps[-1].energy < 0  # a captured mass costs energy
    stiffer = heavier.replace_element(
        0, dataclasses.replace(heavier.elements[0], material=dataclasses.replace(STEEL, E=4e11))
    )
    before = sum(live.energies())
    assert live.set_frame(stiffer)
    assert np.allclose(live.displacements(), q)
    assert np.isclose(live.jumps[-1].energy, sum(live.energies()) - before)
    assert live.jumps[-1].energy > 0  # the root, bent, now stores more


def test_an_edit_with_a_massless_dof_gaining_mass_carries_on():
    """A lumped beam's turns are condensed out; a point mass's inertia makes one a state."""
    frame = dataclasses.replace(cantilever(1.0, 2), lumped=True)
    live = LiveFrame(frame)
    live.tap(2, (0.0, 1.0))
    run_for(live, 20)
    q = live.displacements()
    assert live.set_frame(frame.with_element(Element(Kind.MASS, 2, value=0.0, inertia=1e-3)))
    assert np.allclose(live.displacements()[[3, 4, 6, 7]], q[[3, 4, 6, 7]])
    assert np.isclose(live.displacements()[8], q[8])  # the tip's turn, now a state of its own


def test_a_layout_change_stops_at_rest():
    frame = cantilever(1.0, 2)
    live = LiveFrame(frame)
    live.tap(2, (0.0, 1.0))
    run_for(live, 20)
    longer = frame.with_node(1.5, 0.0).with_element(Element(Kind.BEAM, 2, 3))
    assert layout_changed(frame, longer)
    assert not live.set_frame(longer)
    assert not live.displacements().any() and sum(live.energies()) == 0.0
    assert live.records.size == 0 and live.columns == longer.n_dof + 2
    moved = longer.replace_node(3, Node(1.6, 0.1))
    assert not layout_changed(longer, moved)
    pinned = longer.replace_node(3, Node(1.5, 0.0, Support.PINNED))
    assert layout_changed(longer, pinned)
    assert not layout_changed(longer, longer.with_element(Element(Kind.SPRING, 3, None, value=1e3, anchor=(1.5, -0.5))))
    assert layout_changed(longer, longer.with_element(Element(Kind.BAR, 0, 3)))


def test_an_edit_while_held_holds_the_new_frame():
    frame = cantilever(1.0, 1)
    live = LiveFrame(frame)
    live.hold(1, (0.0, 0.002))
    stiffer = frame.replace_element(
        0, dataclasses.replace(frame.elements[0], material=dataclasses.replace(STEEL, E=4e11))
    )
    assert live.set_frame(stiffer)
    assert live.held is not None and live.displacements()[4] == 0.002
    assert np.isclose(live.member_forces()[0, 1], 3 * 4e11 * frame.elements[0].section.inertia * 0.002)


def test_a_frame_that_cant_run_stands_still():
    frame = Frame((Node(0.0, 0.0, Support.CLAMPED), Node(1.0, 0.0)), (Element(Kind.SPRING, 0, 1, value=1e3),))
    live = LiveFrame(frame)
    assert live.error
    live.tap(1, (0.0, 1.0))
    assert live.advance(1.0) == 0 and not live.displacements().any()
    assert not live.set_frame(cantilever(1.0, 1))  # a new layout: it runs from rest
    assert live.error is None


def test_the_step_and_the_pace():
    frame = cantilever(1.0, 4)
    live = LiveFrame(frame)
    f1 = float(live.result.hz[0])
    assert np.isclose(live.step_size(), 1 / (f1 * SAMPLES_A_PERIOD))
    assert np.isclose(pace(live.result), SHOW_HZ / f1)
    live.set_drive(Drive(4, 1, 1.0, 10 * f1))
    assert np.isclose(live.step_size(), 1 / (10 * f1 * SAMPLES_A_PERIOD))


def test_reset_goes_back_to_rest():
    live = LiveFrame(cantilever(1.0, 2), Drive(2, 1, 10.0, 20.0))
    run_for(live, 50)
    live.reset()
    assert live.t == 0.0 and live.theta == 0.0 and live.records.size == 0 and not live.jumps
    assert not live.displacements().any()
