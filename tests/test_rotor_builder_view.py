"""The Rotor builder page's view model (`view_models/rotor_builder.py`, #478 Phase 5): its runs, its hand, and what
each panel shows."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vib_tutorial.core.rotor_builder import RPM, assemble
from vib_tutorial.course.rotor_builder_trials import FILMS, OVERHUNG, TRIALS, UNIFORM
from vib_tutorial.view_models import rotor_builder as v
from vib_tutorial.view_models.rotor_builder import BuilderState, Start


def state(rotor=OVERHUNG, **changes) -> BuilderState:
    return BuilderState("", "", rotor=rotor, **changes)


def test_each_start_sets_the_run_going_as_it_says():
    rest = v.live(state(rpm=3000.0, start=Start.REST))
    up = v.live(state(rpm=3000.0, start=Start.RUN_UP, ramp=200.0))
    at = v.live(state(rpm=3000.0, start=Start.SPEED))
    mode = v.live(state(rpm=3000.0, start=Start.MODE, mode=1))
    assert rest is not None and up is not None and at is not None and mode is not None
    assert rest.omega == 0.0 and rest.target == pytest.approx(3000 * RPM) and not rest.z.any()
    assert up.ramp == pytest.approx(200 * RPM)
    assert at.omega == pytest.approx(3000 * RPM) and not at.z.any()
    assert mode.omega == pytest.approx(3000 * RPM) and v._reach(mode.q, mode.rotor) == pytest.approx(v.TAP_REACH)


def test_a_rotor_that_cant_be_worked_out_has_no_run_and_says_why():
    lame = dataclasses.replace(FILMS, bearings=FILMS.bearings[:1])
    s = state(lame)
    assert v.live(s) is None and isinstance(v.solved(lame), str)
    assert v.solved(lame) in v.summary(lame, 0.0)
    side = v.side_view(s, None, v.Display(), 0.2)
    assert side.q is None and side.text == v.solved(lame)
    assert v.free_body(s, None, v.Display())[0] is None


def test_the_hands_pull_holds_the_node_where_it_is_pulled():
    run = v.live(state(UNIFORM, rpm=0.0, start=Start.REST))
    assert run is not None
    node, pull = 6, 50e-6
    f = v.hand_force(run, node, pull)
    a = assemble(UNIFORM)
    load = np.zeros(a.n)
    load[4 * node + 2] = f.imag
    held = np.linalg.solve(a.K, load)
    assert held[4 * node + 2] == pytest.approx(pull, rel=0.02)  # the basis's statics, against the whole model's


def test_a_tap_gives_the_energy_its_pull_would_store():
    run = v.live(state(UNIFORM, rpm=0.0, start=Start.REST))
    assert run is not None
    node = 6
    j = v.tap_impulse(run, node)
    run.tap(node, j)
    assert j.imag < 0 and run.energy() == pytest.approx(0.5 * v.TAP_REACH**2 / v.flexibility(run, node))


def test_the_side_view_shades_the_moments_and_draws_the_bearings_pushes():
    s = state(rpm=3000.0, start=Start.SPEED)
    run = v.live(s)
    assert run is not None
    run.advance(0.5)
    display = v.Display()
    side = v.side_view(s, run, display, 0.2)
    assert side.gain == pytest.approx(v.SWING * 0.2 / v.recent_reach(run))
    assert side.q is not None and v._reach(side.q, s.rotor) <= v.SWING * 0.2 + 1e-12
    assert side.strokes and all(1 <= st.level <= v.LEVELS for st in side.strokes)
    assert max(st.level for st in side.strokes) == v.LEVELS
    assert len(side.pushes) == 2 and max(abs(p.size) for p in side.pushes) == pytest.approx(1.0)
    assert "3000 rpm" in side.text and "times larger" in side.text
    still = v.live(s.with_(start=Start.REST))
    assert "Still" in v.side_view(s, still, v.Display(), 0.2).text


def test_the_3d_view_trails_each_nodes_orbit():
    run = v.live(state(rpm=3000.0, start=Start.SPEED))
    assert run is not None
    run.advance(0.5)
    w = v.whirl_view(run)
    assert w is not None and len(w.orbits) == OVERHUNG.nodes.size
    assert max(float(np.abs(o).max()) for o in w.orbits) <= v.WHIRL + 1e-12
    assert all(len(o) <= v.ORBIT_POINTS for o in w.orbits)  # every k-th sample: a stiff rotor steps short
    assert np.allclose(w.orbits[0][-1], w.q[[0, 2]])  # ending on the motion now


def test_the_free_bodies_add_up():
    s = state(rpm=3000.0, start=Start.SPEED, picked=("disc", 0))
    run = v.live(s)
    assert run is not None
    run.advance(0.3)
    body, what = v.free_body(s, run, v.Display())
    assert body is not None and "Disk 1" in what
    names = [a.name for a in body.arrows]
    assert names == ["unbalance", "shaft"] and [a.name for a in body.aside] == ["gyroscopic"]
    total = sum(a.value * np.array(a.direction) for a in body.arrows)
    assert total == pytest.approx(body.net.value * np.array(body.net.direction), rel=1e-6, abs=1e-9)
    bearing, what = v.free_body(s.with_(picked=("bearing", 1)), run, v.Display())
    assert bearing is not None and [a.name for a in bearing.arrows] == ["spring", "damper"] and "bearing 2" in what

    assert v.body_part(s.with_(picked=("section", 0))) == ("disc", 0)


def test_the_campbell_tab_finds_the_fans_criticals():
    s = state(rpm=3000.0)
    sw = v.swept(OVERHUNG, 12000.0)
    assert not isinstance(sw, str)
    cv = v.campbell_view(s, sw, 3000.0)
    assert [round(r) for r in cv.sharp[0]] == [4091, 5480, 9507]
    assert "36.4 %" in cv.note and cv.onset is None and "Stable to 12000 rpm" in cv.zeta_note


def test_the_run_up_builds_its_points_on_the_steady_curve_and_a_change_mutes_them():
    s = state(rpm=2000.0, start=Start.RUN_UP, ramp=200.0, top_rpm=3000.0)
    run = v.live(s)
    assert run is not None
    while run.t < 10.0:
        run.advance(10.0 - run.t)
    curve = v.steady(OVERHUNG, 3000.0)
    assert not isinstance(curve, str)
    rv = v.response_view(s, run, curve, None)
    assert len(rv.points) == 1 and not rv.points[0].stale
    p = rv.points[0]
    pick = (p.rpm > 1000) & (p.rpm < 1900)
    steady = np.interp(p.rpm[pick], rv.rpm, rv.orbit)
    assert np.median(np.abs(p.orbit[pick] / steady - 1)) < 0.05
    assert "peaks at" in rv.note
    heavier = dataclasses.replace(OVERHUNG, internal=1e-6)
    assert run.set_rotor(heavier)
    stale = v.run_points(s, run, v.probe_at(s))
    assert stale[0].stale


def test_the_assembly_tab_tints_the_picked_parts_share():
    s = state(UNIFORM, picked=("section", 1))
    av = v.assembly_view(s, 0.0)
    whole = av.blocks[0]
    assert whole.tint is not None and whole.tint.any() and "section 2's share" in av.note
    assert "Section 2" in av.blocks[1].text and av.blocks[3].matrix is not None
    g = v.assembly_view(s.with_(matrix=v.Matrix.G), 0.0)
    assert "Gyroscopic" in g.note


def test_the_trials_open_and_the_modes_table_reads():
    for t in TRIALS:
        run = v.live(t)
        assert run is not None, t.name
        rows = v.mode_rows(t.rotor, t.rpm)
        assert rows and rows[0][0] == "1", t.name
    assert v.probe_at(state()) == OVERHUNG.node_at(OVERHUNG.discs[0].z)


def test_a_disk_that_does_not_tilt_has_no_gyroscopic_moment_to_show():
    """The opening rotor's disk sits at midspan: in its first mode it doesn't tilt, and its moment is rounding,
    drawn as 0 rather than "3×10⁻⁸ nN·m" (`NEGLIGIBLE_MOMENT`)."""
    from vib_tutorial.course.rotor_builder_trials import OPENING

    run = v.live(OPENING)
    assert run is not None
    run.set_ramp(OPENING.ramp)
    run.advance(1.0)
    body, _ = v.free_body(OPENING, run, v.Display())
    assert body is not None and body.aside[0].value == 0.0 and body.aside[0].label.endswith("= 0 N·m")
