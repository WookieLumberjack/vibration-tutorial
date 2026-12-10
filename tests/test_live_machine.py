"""Machinery diagnostics live (`view_models/live_machine.py`, #478 Phase 5): the casing turns with the shaft, its
lines and impacts read as the steady machine's, the envelope finds BPFO, a run-up's tracked orders follow their
steady curves, a knock rings the resonance, live changes, and the shaft's faults on the probes."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from vib_tutorial.core import diagnostics as dg
from vib_tutorial.core.diagnostics import FS, BearingFault, Casing, CasingStepper, GearFault, hermite_angle
from vib_tutorial.core.rotor_modes import campbell
from vib_tutorial.core.rotor_simulator import RPM
from vib_tutorial.view_models.live_machine import SIGNAL_S, LiveMachine, ShaftFault, shaft_system

BAND = (2550.0, 3450.0)  # round the casing's 3 kHz resonance


def running(rpm: float, until: float, fault: ShaftFault = ShaftFault.NONE, casing: Casing | None = None):
    m = LiveMachine(fault, casing)
    m.set_ramp(3000.0)
    m.set_speed(rpm)
    while m.t < until - 0.5 * m.sim.step_size():
        m.advance(min(1 / 60, until - m.t))
    return m


@pytest.fixture(scope="module")
def steady() -> LiveMachine:
    return running(1797.0, 6.0)


def test_the_angle_between_shaft_samples_is_exact_while_the_speed_ramps():
    t = np.linspace(0.0, 1.0, 11)
    w = 10.0 + 30.0 * t  # rad/s, ramping
    phase = 10.0 * t + 15.0 * t * t
    at = np.linspace(0.0, 1.0, 1001)
    theta, speed, alpha = hermite_angle(t, phase, w, at)
    assert theta == pytest.approx(10.0 * at + 15.0 * at * at, abs=1e-12)
    assert speed == pytest.approx(10.0 + 30.0 * at) and alpha == pytest.approx(np.full(at.size, 30.0))


def test_the_casing_turns_with_the_shaft(steady):
    t, y = steady.signal.window(1.0)
    assert np.diff(t) == pytest.approx(np.full(t.size - 1, 1 / FS))
    assert y[-1, 1] == pytest.approx(steady.sim.phase, abs=steady.sim.omega / FS)  # the angle, to a sample's turn
    assert y[-1, 2] == pytest.approx(1797.0 / 60.0)
    assert steady.pinion_angle() == steady.sim.phase


def test_a_healthy_gearbox_reads_its_shafts_and_its_mesh(steady):
    sp = steady.spectrum()
    assert sp is not None
    speed = 1797.0 / 60.0
    c = steady.casing
    for order in (1, 2):
        assert dg.line_amplitude(sp.freqs, sp.amplitude, order * speed) == pytest.approx(
            float(c.steady(order, speed)), rel=0.03
        )
    for h, a in enumerate(c.mesh(speed), start=1):
        assert dg.line_amplitude(sp.freqs, sp.amplitude, h * c.teeth * speed) == pytest.approx(a, rel=0.02)
    assert steady.kurtosis() < 3.0  # steady sines are flatter-topped than noise
    t, _ = steady.recent()
    assert t[-1] - t[0] == pytest.approx(SIGNAL_S, abs=2 / FS)


def test_the_envelope_finds_an_outer_race_defect_the_plain_spectrum_loses():
    m = running(1797.0, 6.0, casing=Casing(bearing_fault=BearingFault.OUTER, noise=1.0))
    bpfo = m.casing.bearing.frequencies(1797.0 / 60.0)["BPFO"]
    sp, env = m.spectrum(), m.envelope_spectrum(BAND)
    assert sp is not None and env is not None
    plain = dg.line_amplitude(sp.freqs, sp.amplitude, bpfo)
    found = dg.line_amplitude(env.freqs, env.amplitude, bpfo)
    assert found > 5 * plain and found > 5 * float(np.median(env.amplitude))
    assert m.kurtosis() < 3.5 < 5.0 < m.kurtosis(BAND)  # buried in the whole record, impulsive in its band
    assert 10 <= len(m.impacts) <= 16 and m.since_impact() < 1.0 / bpfo * 1.1
    assert m.defect_angle() == 0.0  # an outer race's stays in the load zone


def test_an_inner_race_defect_has_sidebands_at_the_shafts_speed():
    m = running(1797.0, 6.0, casing=Casing(bearing_fault=BearingFault.INNER, noise=1.0))
    speed = 1797.0 / 60.0
    bpfi = m.casing.bearing.frequencies(speed)["BPFI"]
    env = m.envelope_spectrum(BAND)
    assert env is not None
    _, a = dg.sidebands(env.freqs, env.amplitude, bpfi, speed, 1)
    floor = float(np.median(env.amplitude))
    assert a[1] > 5 * floor and min(a[0], a[2]) > 0.25 * a[1]
    assert m.defect_angle() == m.sim.phase  # it turns with the shaft


def test_a_ball_defect_rides_with_the_cage():
    m = running(1797.0, 1.0, casing=Casing(bearing_fault=BearingFault.BALL))
    ftf = m.casing.bearing.frequencies(1.0)["FTF"]
    assert m.cage_angle() == pytest.approx(ftf * m.sim.phase) and m.defect_angle() == m.cage_angle()
    assert running(1797.0, 0.1).defect_angle() is None


def test_a_run_up_tracks_its_orders_on_their_steady_curves():
    m = running(600.0, 2.0)
    m.run_up(4200.0, 20.0)
    while m.t < 22.0:
        m.advance(1 / 60)
    rec = m.run_record()
    assert rec.t[0] >= 2.0 and np.diff(rec.t) == pytest.approx(np.full(rec.t.size - 1, 1 / dg.RUN_FS))
    assert rec.speed[0] * 60 == pytest.approx(600.0, abs=1.0) and rec.speed[-1] * 60 == pytest.approx(4200.0)
    om = dg.order_map(rec, per_rev=64)
    one = dg.order_track(om, 1)
    steady_one = m.casing.steady(1, om.speed)
    assert one.max() == pytest.approx(steady_one.max(), rel=0.03)
    assert om.speed[one.argmax()] * 60 == pytest.approx(om.speed[steady_one.argmax()] * 60, rel=0.03)
    two = dg.order_track(om, 2)
    assert om.speed[two.argmax()] * 60 == pytest.approx(0.5 * 40.0 * 60, rel=0.05)  # 2X crosses the mode at half


def test_a_knock_rings_the_casings_resonance():
    m = running(1797.0, 2.0, casing=Casing(noise=0.0))
    m.knock()
    assert m.changed_at == m.t
    m.advance(0.5)
    _, x = m.recent()
    assert np.abs(x[: int(0.005 * FS)]).max() == pytest.approx(dg.KNOCK, abs=2.0)  # the mesh's lines beside it
    ring = x[: int(0.05 * FS)]  # the ring, over its first 50 ms
    f = np.fft.rfftfreq(ring.size, 1 / FS)
    above = f > 2000.0
    assert f[above][np.argmax(np.abs(np.fft.rfft(ring))[above])] == pytest.approx(3000.0, rel=0.02)


def test_a_live_change_rings_on_and_is_measured_from():
    m = running(1797.0, 1.0)
    m.set_casing(replace(m.casing, gear=GearFault.ECCENTRIC))
    assert m.changed_at == m.t and m.edits[-1] == m.t and m.spectrum() is None  # nothing since the change yet
    m.advance(1.0)
    sp = m.spectrum()
    assert sp is not None
    mesh, shaft = 27 * 1797.0 / 60.0, 1797.0 / 60.0
    _, a = dg.sidebands(sp.freqs, sp.amplitude, mesh, shaft, 1)
    assert min(a[0], a[2]) > 0.05  # sidebands at ± 1X now
    m.set_casing(m.casing)  # no change: nothing marked
    assert len(m.edits) == 1


def test_the_casing_is_one_run_whatever_the_chunks():
    casing = Casing(noise=0.0, slip=0.0, bearing_fault=BearingFault.OUTER)
    a, b = running(1797.0, 0.5, casing=casing), running(1797.0, 0.5, casing=casing)
    for m, chunk in ((a, 1 / 60), (b, 1 / 7)):
        while m.t < 2.0 - 0.5 * m.sim.step_size():
            m.advance(min(chunk, 2.0 - m.t))
    ta, ya = a.signal.window(1.0)
    tb, yb = b.signal.window(1.0)
    assert ta == pytest.approx(tb) and ya[:, 0] == pytest.approx(yb[:, 0], abs=1e-9)


def test_a_stepper_starts_its_impacts_afresh_on_a_new_defect():
    stepper = CasingStepper(Casing())
    stepper.set_casing(Casing(bearing_fault=BearingFault.OUTER), theta=100.0)
    ratio = Casing(bearing_fault=BearingFault.OUTER).defect_ratio()
    assert ratio * 100.0 / (2 * math.pi) <= stepper._next <= ratio * 100.0 / (2 * math.pi) + 1.0


def test_a_cracked_shafts_2x_peaks_at_half_its_critical():
    system = shaft_system(ShaftFault.CRACK)
    critical = min(w for w, r, _ in campbell(system, 3000.0 / RPM).criticals if r > 0) * RPM
    m = running(500.0, 2.0, ShaftFault.CRACK)
    m.run_up(2000.0, 15.0)
    while m.t < 17.0:
        m.advance(1 / 60)
    sweep = m.sweeps[-1].sweep
    for order in (1, 2):
        _, w = sweep.peak(1, "y", order)
        assert w * RPM == pytest.approx(critical / order, rel=0.04)


def test_a_rub_bows_the_shaft_and_its_1x_spirals_against_the_spin():
    m = running(1300.0, 18.0, ShaftFault.RUB)
    t, _, v = m.trend("x")
    assert t.size == len(m.sweeps[-1].sweep) and np.all(np.diff(t) > 0)
    late = t > 3.0
    lag = -np.degrees(np.unwrap(np.angle(v[late])))
    assert abs(v[late][-1]) > 10 * abs(v[late][0])
    assert lag[-1] - lag[0] > 20.0  # the high spot moves round against the spin


def test_a_hot_journal_spirals_out_past_its_onset():
    m = running(1450.0, 30.0, ShaftFault.MORTON)
    _, _, v = m.trend("forward")
    lag = -np.degrees(np.unwrap(np.angle(v)))
    assert abs(v[-1]) > 100e-6 and lag[-1] - lag[0] > 180.0
    assert m.sim.film_bow != 0 and m.sim.thermal_bow == 0


def test_a_shaft_fault_changed_as_it_runs_carries_the_motion_on():
    m = running(1300.0, 2.0)
    before = m.sim.state.copy()
    m.set_shaft(ShaftFault.MORTON)
    assert m.fault is ShaftFault.MORTON and m.system.morton is not None
    assert m.sim.state == pytest.approx(before) and m.rev_times == [] and len(m.sweeps) == 2
    t, x, y = m.orbit(0.5)
    assert t.size and np.abs(x + 1j * y).max() < 50e-6
    m.start(rpm=600.0)
    assert m.t == 0.0 and m.signal.size == 0 and m.system.morton is not None
