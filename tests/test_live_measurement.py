"""The Rotor measurements page's live run (`view_models/live_measurement.py`, #478 Phase 6): the Rotor builder's rotor
run up and coasted down, read by its probes and pedestal transducers, tracked two ways."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from vib_tutorial.core import rotor_measurements as rm
from vib_tutorial.core.rotor_builder import assemble
from vib_tutorial.course.rotor_builder_trials import OPENING_ROTOR
from vib_tutorial.view_models.live_measurement import SLOW_ROLL_REVS, TOP_REVS, LiveMeasurement, Setup, Stage

QUIET = Setup(probe_noise=0.0, velocity_noise=0.0)
SPLIT = 2878.0  # rpm: the opening rotor's second critical, the probes' largest


def run_to_end(run, frame=1 / 3):
    while not run.finished:
        run.advance(frame)
    return run


@pytest.fixture(scope="module")
def measured():
    """The opening rotor at the page's ramps, with noise, and a 1 s band filter."""
    return run_to_end(LiveMeasurement(OPENING_ROTOR, 6000.0, 300.0, Setup(settling=1.0)))


def test_the_schedule(measured):
    stages = [g.stage for g in measured.legs]
    assert stages == [Stage.SLOW_ROLL, Stage.UP, Stage.TOP, Stage.DOWN]
    slow, up, top, down = measured.legs
    assert len(slow.dft) == SLOW_ROLL_REVS - 1  # the revolution under way at the start is skipped
    assert len(top.dft) == pytest.approx(TOP_REVS, abs=1)
    r, _ = up.arrays()
    assert np.all(np.diff(r) > 0) and r[0] < 400 and r[-1] > 5900
    r, _ = down.arrays()
    assert np.all(np.diff(r) < 0) and r[-1] < 400
    assert up.rate == 500.0 and down.rate == 250.0
    assert measured.rpm == pytest.approx(300.0)
    t = measured.t
    measured.advance(0.5)  # done: it turns on at slow roll, and the legs are closed
    assert measured.t == pytest.approx(t + 0.5, abs=2e-3) and len(down.dft) == len(r)


def test_it_starts_in_its_steady_state():
    """At slow roll the tracked vectors are the steady ones, the bow's shape in the run's Ritz basis."""
    bow = rm.Bow(10e-6, 1.0)
    run = LiveMeasurement(OPENING_ROTOR, 6000.0, 300.0, dataclasses.replace(QUIET, bow=bow))
    while run.stage is Stage.SLOW_ROLL:
        run.advance(0.25)
    steady = rm.steady_vectors(assemble(OPENING_ROTOR), run.sensors, np.array([300.0]), bow)[0]
    probes = np.array([s.kind is rm.Kind.PROBE for s in run.sensors])
    assert run.slow_roll[probes] == pytest.approx(steady[probes], rel=1e-4)  # the bow, in the basis: exact
    assert run.slow_roll[~probes] == pytest.approx(steady[~probes], rel=0.01)  # the pedestals' motion, by the modes


def test_the_slow_roll_vector_is_the_bow_and_the_runout():
    bow, runout = rm.Bow(10e-6, 1.0), rm.Runout(4e-6, 2.0, 2e-6)
    run = LiveMeasurement(OPENING_ROTOR, 6000.0, 300.0, dataclasses.replace(QUIET, bow=bow, runout=runout))
    while run.stage is Stage.SLOW_ROLL:
        run.advance(0.25)
    probe = run.sensors[0]
    b = rm.rows(OPENING_ROTOR, (probe,))[0] @ rm.bow_shape(OPENING_ROTOR, bow)  # the bow where the probe reads it
    assert run.slow_roll[0] == pytest.approx(b + runout.vector(probe), rel=0.01)
    leg = run.leg(Stage.SLOW_ROLL)
    assert leg is not None
    # the band filter started settled there, bar its 2X ripple: V*/(1 + (2Ωτ)²) at the marks, 0.85 % here
    assert leg.band[0][0] == pytest.approx(run.slow_roll[0], rel=0.015)


def test_a_ramp_moves_the_peak_its_way_and_lowers_it(measured):
    a = assemble(OPENING_ROTOR)
    rpm = np.linspace(2500.0, 3300.0, 801)
    steady = np.abs(rm.steady_vectors(a, measured.sensors, rpm, rm.Bow())[:, 1])
    assert rpm[np.argmax(steady)] == pytest.approx(SPLIT, abs=2)
    for stage, past in ((Stage.UP, 1), (Stage.DOWN, -1)):
        leg = measured.leg(stage)
        assert leg is not None
        r, v = leg.arrays()
        i = int(np.argmax(np.abs(v[:, 1])))
        assert past * (r[i] - SPLIT) > 20  # up: later; down: earlier
        assert np.abs(v[i, 1]) < 0.8 * steady.max()  # no time to build up


def test_a_narrow_filter_clips_the_peak(measured):
    leg = measured.leg(Stage.UP)
    assert leg is not None
    _, dft = leg.arrays()
    _, band = leg.arrays(band=True)
    assert np.abs(band[:, 1]).max() < 0.7 * np.abs(dft[:, 1]).max()


def test_the_noise_is_on_the_raw_samples():
    still = dataclasses.replace(
        OPENING_ROTOR, discs=tuple(dataclasses.replace(d, unbalance=0.0) for d in OPENING_ROTOR.discs)
    )
    run = LiveMeasurement(still, 6000.0, 300.0, Setup(probe_noise=1e-6, velocity_noise=1e-4))
    run.advance(1.0)
    _, y = run.raw.window(1.0)
    s = y[:, 2:]
    velocity = np.array([x.kind is rm.Kind.VELOCITY for x in run.sensors])
    assert s[:, ~velocity].std(axis=0) == pytest.approx(1e-6, rel=0.1)
    assert s[:, velocity].std(axis=0) == pytest.approx(1e-4, rel=0.1)
    assert run.rpm == pytest.approx(300.0)


def test_the_probes_distance_is_the_runs():
    run = LiveMeasurement(OPENING_ROTOR, 6000.0, 300.0, dataclasses.replace(QUIET, distance=0.1))
    assert [s.z for s in run.sensors[:4]] == pytest.approx([0.1, 0.1, 0.9, 0.9])


@pytest.fixture(scope="module")
def one_mode_runs():
    """A single mode (3000 rpm, ζ 2 %) by its constant force, quiet: slowly, and at a fast ramp."""
    r = rm.one_mode(3000.0, 0.02, unbalance=False)
    push = rm.push_size(r, 0.02)
    slow = run_to_end(LiveMeasurement(r, 6000.0, 300.0, dataclasses.replace(QUIET, push=push, accel=10.0, decel=10.0)))
    fast = run_to_end(
        LiveMeasurement(r, 6000.0, 300.0, dataclasses.replace(QUIET, push=push, accel=2000.0, decel=2000.0))
    )
    return r, push, slow, fast


def test_a_single_modes_slow_run_follows_its_steady_curve(one_mode_runs):
    r, push, slow, _ = one_mode_runs
    rpm, V = slow.leg(Stage.UP).arrays()
    steady = rm.steady_vectors(assemble(r), slow.sensors, rpm, rm.Bow(), push)
    assert np.abs(V - steady).max() < 0.05 * rm.ONE_MODE_PEAK
    assert slow.slow_roll[0] == pytest.approx(steady[0, 0], abs=0.02 * abs(steady[0, 0]))  # the static deflection


def test_a_single_modes_fast_run_peaks_late_and_low_going_up_and_early_coming_down(one_mode_runs):
    _, _, slow, fast = one_mode_runs

    def peak(run, stage):
        rpm, V = run.leg(stage).arrays()
        k = int(np.argmax(np.abs(V[:, 0])))
        return rpm[k], abs(V[k, 0])

    up, down, steady = peak(fast, Stage.UP), peak(fast, Stage.DOWN), peak(slow, Stage.UP)
    assert steady[0] == pytest.approx(3000.0, rel=0.01)
    assert up[0] > 1.01 * steady[0] and down[0] < 0.99 * steady[0]
    assert up[1] < 0.9 * steady[1] and down[1] < 0.9 * steady[1]
