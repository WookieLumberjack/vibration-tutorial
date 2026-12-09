"""The drive train run live (`core/torsional_run.py`, #478 Phase 5): its start-up is the start-up's, its steady
swing at a dwell is the steady response's, the drive ramps, a live change keeps each disk's momentum and books
its energy, the hand twists it, and the books close."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core import torsional as tor
from vib_tutorial.core import torsional_run as run_
from vib_tutorial.core import torsional_startup as st

DRIVE = st.Motor(st.MotorKind.DRIVE, 50.0, 2, 1600.0, 0.2)


def run(sim: run_.TrainSimulator, until: float, chunk: float = 0.1) -> list[run_.TrainSamples]:
    """Step to `until` in chunks (an advance is capped at MAX_STEPS_PER_ADVANCE steps)."""
    out = []
    while sim.t < until - 0.5 * sim.h:
        out.append(sim.advance(min(chunk, until - sim.t)))
    return out


def joined(parts: list[run_.TrainSamples], name: str) -> np.ndarray:
    return np.concatenate([getattr(p, name) for p in parts])


def no_excitation(train: tor.DriveTrain) -> tor.DriveTrain:
    links = tuple(dataclasses.replace(x, error=0.0) if isinstance(x, tor.Mesh) else x for x in train.links)
    return train.with_(excitation=None, links=links)


@pytest.mark.parametrize("name", list(st.STARTUPS))
def test_a_start_up_is_the_start_ups_own(name):
    """With nothing pulsing, a start-up on its motor steps as `StartUpSimulator` does: the same update, an input
    per disk instead of two."""
    train = no_excitation(next(p.train for p in tor.PRESETS if p.name == name))
    startup = st.STARTUPS[name].startup
    old, new = st.StartUpSimulator(train, startup), run_.TrainSimulator(train, startup.motor, startup.load)
    assert new.h == old.h
    a, b = old.advance(0.4), new.advance(0.4)
    assert np.allclose(b.links, a.links.T, rtol=0, atol=1e-8 * np.abs(a.links).max())
    assert np.allclose(b.rpm, a.rpm, rtol=1e-9)


def dwell(sim: run_.TrainSimulator, settle: float, window: float = 1.0) -> tuple[float, np.ndarray]:
    """Held at its speed: the motor's mean rpm and each link's swing, half its range, over `window`."""
    run(sim, settle)
    parts = run(sim, sim.t + window)
    links = joined(parts, "links")
    rpm = float(joined(parts, "speeds")[:, 0].mean()) * 60.0 / run_.TWO_PI
    return rpm, 0.5 * (links.max(axis=0) - links.min(axis=0))


def with_slopes(sim: run_.TrainSimulator, rpm: float) -> tor.DriveTrain:
    return sim.damped(rpm)


@pytest.mark.slow
@pytest.mark.parametrize(
    ("train", "breakdown", "load", "rpm"), [(tor.FAN, 1600.0, 300.0, 1400.0), (tor.COMPRESSOR, 6000.0, 600.0, 1300.0)]
)
def test_a_dwell_swings_as_the_steady_response_says(train, breakdown, load, rpm):
    """Held at a speed, each link swings as `forced_response` has it (the orders' amplitudes summed: over a
    second their peaks line up), the tooth-pass's kilohertz included, once the motor's and the load's slopes
    are counted as the dampers they are."""
    sim = run_.TrainSimulator(train, dataclasses.replace(DRIVE, breakdown=breakdown), load, rpm=rpm)
    at, swing = dwell(sim, rpm / run_.RAMP_RPM_PER_S + 8.0)
    theory = tor.forced_response(with_slopes(sim, at), np.array([at])).total()[:, 0]
    assert swing == pytest.approx(theory, rel=0.005)


def test_the_drive_ramps_to_its_speed_and_holds_it():
    """Its synchronous speed ramps at RAMP_RPM_PER_S to a slip above the speed set, where the motor's curve carries
    the train's drag (slip compensation): the motor then runs at the speed set."""
    sim = run_.TrainSimulator(tor.FAN, DRIVE, 300.0, rpm=600.0)
    assert sim.set_rpm == 600.0
    run(sim, 1.0)
    assert sim.sync_rpm == pytest.approx(run_.START_HZ * 60 / 2 + run_.RAMP_RPM_PER_S, rel=1e-9)  # 1 Hz on 2 pole pairs
    run(sim, 8.0)
    slip = run_.steady_slip(tor.FAN, DRIVE, 300.0, 600.0 * run_.TWO_PI / 60)
    assert sim.sync_rpm == pytest.approx(600.0 + slip * 1500.0) and sim.rpm == pytest.approx(600.0, rel=1e-3)
    sim.set_speed(300.0)
    t0 = sim.t
    run(sim, t0 + 1.0)
    assert sim.sync_rpm == pytest.approx(600.0 + slip * 1500.0 - run_.RAMP_RPM_PER_S, rel=1e-9)
    run(sim, t0 + 5.0)
    assert sim.rpm == pytest.approx(300.0, rel=1e-3)


def test_slip_compensation_meets_the_drag():
    speed = 1480 * run_.TWO_PI / 60
    s = run_.steady_slip(tor.FAN, DRIVE, 300.0, speed)
    assert DRIVE.cage(s)[0] == pytest.approx(st.drag(tor.FAN, st.StartUp(DRIVE, 300.0), speed), rel=1e-12)
    assert 0 < s < DRIVE.breakdown_slip
    assert run_.steady_slip(tor.FAN, DRIVE, 1e6, speed) == DRIVE.breakdown_slip  # more than it can carry


def test_a_faster_setting_shortens_the_step_for_its_pulses():
    train = tor.FAN.with_(excitation=tor.Excitation(1, ((50.0, 10.0),)))  # a fiftieth order: the step is its
    sim = run_.TrainSimulator(train, DRIVE, 300.0, rpm=1500.0)
    h = sim.h
    sim.set_speed(3000.0)
    assert sim.h <= h / 2  # twice as fast, its slip more: a power of two at least half


def test_a_heavier_disk_keeps_its_momentum_and_the_jump_is_booked():
    sim = run_.TrainSimulator(tor.FAN, DRIVE, 300.0, rpm=900.0)
    run(sim, 3.0)
    n = sim.n
    momentum = np.array([d.inertia for d in sim.train.discs]) * sim.z[n:]
    angles = sim.z[:n].copy()
    before = sim.stored()
    heavier = sim.train.with_disc(1, dataclasses.replace(sim.train.discs[1], inertia=20.0))
    assert sim.set_train(heavier)
    assert np.allclose(np.array([d.inertia for d in heavier.discs]) * sim.z[n:], momentum)
    assert np.array_equal(sim.z[:n], angles)
    assert sim.changes == pytest.approx(sim.stored() - before, rel=1e-12)
    assert sim.changes < 0  # slower at the same momentum: less kinetic energy
    assert sim.advance(0.01).changes[-1] == sim.changes


def test_a_stiffer_shaft_keeps_its_twist_and_books_half_dk_twist_squared():
    sim = run_.TrainSimulator(tor.FAN, DRIVE, 300.0, rpm=900.0)
    run(sim, 3.0)
    twist = sim.z[0] - sim.z[1]
    old = sim.train.links[0]
    assert isinstance(old, tor.Shaft)
    stiffer = sim.train.with_link(0, dataclasses.replace(old, stiffness=2 * old.stiffness))
    changes = sim.changes
    assert sim.set_train(stiffer)
    assert sim.changes - changes == pytest.approx(0.5 * old.stiffness * twist**2, rel=1e-9)


def test_a_new_shape_is_not_a_live_change():
    sim = run_.TrainSimulator(tor.FAN, DRIVE, 300.0, rpm=900.0)
    assert not sim.set_train(tor.FAN.inserted(0))
    assert not sim.set_train(tor.COMPRESSOR)


def test_twisted_by_hand_and_let_go_it_rings_at_its_mode():
    """Held, the hand's torque does work on the disk; let go, the coupling rings at the train's mode, the
    motor's slope a damper on it (ζ about 0.18: an induction motor damps the train it drives)."""
    sim = run_.TrainSimulator(no_excitation(tor.FAN), DRIVE, 300.0, rpm=600.0)
    run(sim, 5.0)
    sim.hand(1, -2000.0)  # holding the fan back
    held = run(sim, sim.t + 0.05, chunk=0.01)
    assert joined(held, "hand_work")[-1] < 0  # against its turning: the hand takes energy out
    sim.hand(1, 0.0)
    parts = run(sim, sim.t + 0.3)
    damped = tor.modes(with_slopes(sim, sim.rpm))[0]
    period = 1.0 / (damped.freq_hz * math.sqrt(1 - damped.zeta**2))
    x = joined(parts, "links")[:, 0]
    w = round(period / sim.h)
    ring = (
        x[w // 2 : -w // 2] - np.convolve(x, np.ones(w) / w, mode="same")[w // 2 : -w // 2]
    )  # the speeding up taken out
    t = joined(parts, "t")[w // 2 : -w // 2]
    crossings = t[1:][np.sign(ring[:-1]) != np.sign(ring[1:])][:5]
    assert crossings.size == 5
    assert 2.0 * np.diff(crossings).mean() == pytest.approx(period, rel=0.03)


@pytest.mark.parametrize(
    "case",
    ["fan start", "compressor start", "drive with pulses and a hand"],
)
def test_the_books_close(case):
    """The stored energy against the motor's, the load's, the pulses' and the hand's work, the dampers' loss and
    the changes', to the step's second order."""
    if case == "fan start":
        sim = run_.TrainSimulator(tor.FAN, st.FAN_START.motor, st.FAN_START.load)
    elif case == "compressor start":
        sim = run_.TrainSimulator(tor.COMPRESSOR, st.COMPRESSOR_START.motor, st.COMPRESSOR_START.load)
    else:
        sim = run_.TrainSimulator(tor.GENSET, dataclasses.replace(DRIVE, breakdown=2e4), 1000.0, rpm=900.0)
    parts = run(sim, 0.6, chunk=0.05)
    if case.endswith("hand"):
        sim.hand(4, 500.0)
        parts += run(sim, 0.8, chunk=0.05)
        sim.hand(4, 0.0)
        heavier = sim.train.with_disc(7, dataclasses.replace(sim.train.discs[7], inertia=12.0))
        assert sim.set_train(heavier)
        parts += run(sim, 1.0, chunk=0.05)
    s = {
        k: joined(parts, k) for k in ("stored", "motor_work", "load_work", "pulse_work", "hand_work", "lost", "changes")
    }
    put_in = s["motor_work"] + s["pulse_work"] + s["hand_work"] + s["changes"]
    residual = put_in - s["load_work"] - s["lost"] - s["stored"]
    scale = max(np.abs(v).max() for v in s.values())
    assert np.abs(residual).max() < 1e-4 * scale
    if case.endswith("hand"):
        assert s["hand_work"][-1] != 0 and s["changes"][-1] != 0 and s["pulse_work"].any()
