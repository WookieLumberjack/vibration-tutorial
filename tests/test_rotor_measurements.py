"""Measuring a running rotor (`core/rotor_measurements.py`, #478 Phase 6): the sensors' rows, the bow, the runout,
the two tracking filters and whether a rotor can be measured."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core import rotor_measurements as rm
from vib_tutorial.core.rotor_builder import RPM, Rotor, assemble, deflection
from vib_tutorial.core.rotor_builder_sweep import steady_response, unbalance_load, unbalance_response
from vib_tutorial.course.rotor_builder_trials import FREE, MAGNETS, OPENING_ROTOR, OVERHUNG, UNIFORM


def test_a_probe_at_a_node_reads_the_node_less_its_pedestal():
    rotor = OPENING_ROTOR
    q = np.random.default_rng(1).standard_normal(rotor.n_dof)
    node = rotor.node_at(0.5)
    p = rotor.pedestal_dof(0)
    probe = rm.Sensor(rm.Kind.PROBE, 0, 30.0, float(rotor.nodes[node]))
    nx, ny = probe.direction
    C = rm.rows(rotor, (probe,))
    assert C[0] @ q == pytest.approx(nx * (q[4 * node] - q[p]) + ny * (q[4 * node + 2] - q[p + 1]))
    vel = rm.Sensor(rm.Kind.VELOCITY, 1, 0.0, 1.0)
    p1 = rotor.pedestal_dof(1)
    assert rm.rows(rotor, (vel,))[0] @ q == pytest.approx(q[p1 + 1])  # V reads up


def test_a_probe_between_nodes_reads_the_drawn_center_line():
    rotor = OVERHUNG
    q = np.random.default_rng(2).standard_normal(rotor.n_dof)
    z, x, _ = deflection(rotor, q, 40)
    k = 37
    probe = rm.Sensor(rm.Kind.PROBE, 0, 90.0, float(z[k]))  # horizontal: x
    assert rm.rows(rotor, (probe,))[0] @ q == pytest.approx(x[k])


def test_the_sensors_and_their_angles():
    s = rm.sensors(OPENING_ROTOR, ((0.0, 90.0),))
    assert [x.label for x in s] == [
        "Bearing 1 0°",
        "Bearing 1 90°R",
        "Bearing 2 45°L",
        "Bearing 2 45°R",
        "Pedestal 1 H",
        "Pedestal 1 V",
        "Pedestal 2 H",
        "Pedestal 2 V",
    ]
    assert s[0].z == pytest.approx(rm.PROBE_INBOARD) and s[2].z == pytest.approx(1.0 - rm.PROBE_INBOARD)
    assert rm.sensors(UNIFORM)[-1].kind is rm.Kind.PROBE  # no pedestals, no transducers


def test_the_probes_distance_from_their_bearings():
    """Inboard toward the span's middle (never past it), outboard away, at the bearing at 0, on the shaft."""
    rotor = OVERHUNG  # bearings at 0 and 0.6, the disk overhung at 0.8
    assert [rm.probe_z(rotor, i, 0.1) for i in (0, 1)] == pytest.approx([0.1, 0.5])
    assert [rm.probe_z(rotor, i, 0.0) for i in (0, 1)] == pytest.approx([0.0, 0.6])
    assert [rm.probe_z(rotor, i, -0.1) for i in (0, 1)] == pytest.approx([0.0, 0.7])  # outboard; off the shaft: its end
    assert [rm.probe_z(rotor, i, 1.0) for i in (0, 1)] == pytest.approx([0.3, 0.3])  # no further than the middle
    probes = [s.z for s in rm.sensors(rotor, distance=0.05) if s.kind is rm.Kind.PROBE]
    assert probes == pytest.approx([0.05, 0.05, 0.55, 0.55])


def test_a_bow_shows_at_slow_roll_only_off_the_bearing():
    """A bow is 0 at the bearings: a probe there doesn't see it at slow roll; one inboard does, more the further in."""
    a = assemble(OPENING_ROTOR)
    bow = rm.Bow(20e-6, 0.0)
    seen = []
    for d in (0.0, 0.04, 0.15):
        s = rm.sensors(OPENING_ROTOR, distance=d)[:1]
        seen.append(abs(rm.steady_vectors(a, s, np.array([1e-3]), bow)[0, 0]))
    assert seen[0] < 1e-9 * bow.size
    assert 0 < seen[1] < seen[2]


def test_a_bowed_shaft_at_rest_lies_in_its_bow():
    """On two bearings at its ends the bow's load holds the shaft in the bow exactly: K b = K_s b."""
    a = assemble(OPENING_ROTOR)
    bow = rm.Bow(20e-6, 0.5)
    b = rm.bow_shape(OPENING_ROTOR, bow)
    Q = steady_response(a, np.array([1e-3]), np.zeros(a.n), rm.bow_load(a, bow))[0]
    assert np.abs(Q - b).max() < 1e-9 * bow.size
    mid = OPENING_ROTOR.node_at(0.5)
    assert abs(b[4 * mid]) == pytest.approx(bow.size)
    assert np.angle(b[4 * mid]) == pytest.approx(0.5)  # the opening disk's heavy spot is at the mark


def test_the_bow_runs_straight_past_the_bearings():
    rotor = dataclasses.replace(OVERHUNG)
    b = rm.bow_shape(rotor, rm.Bow(1e-5, 0.0)).real
    end = rotor.node_at(0.8)
    brg = rotor.node_at(0.6)
    assert b[4 * brg] == pytest.approx(0.0, abs=1e-18)
    assert b[4 * end] == pytest.approx(b[4 * brg + 1] * 0.2)


def test_steady_vectors_are_the_steady_response_read_by_the_sensors():
    a = assemble(OPENING_ROTOR)
    s = rm.sensors(OPENING_ROTOR)
    rpm = np.array([1000.0, 2900.0])
    V = rm.steady_vectors(a, s, rpm, rm.Bow())
    Q = unbalance_response(a, rpm)
    C = rm.rows(OPENING_ROTOR, s)
    assert V[:, 0] == pytest.approx(Q @ C[0])
    assert V[:, 4] == pytest.approx(1j * rpm * RPM * (Q @ C[4]))  # a velocity is iΩ times the displacement


def test_the_runouts_1x_is_its_patterns_and_each_probe_sees_it_from_its_angle():
    ro = rm.Runout(5e-6, 1.0)
    for angle in (-45.0, 0.0, 45.0):
        probe = rm.Sensor(rm.Kind.PROBE, 0, angle, 0.0)
        assert ro.vector(probe) == pytest.approx(5e-6 * np.exp(1j * (1.0 - math.radians(90.0 - angle))))
    scratched = rm.Runout(0.0, 0.3, 2e-6)
    probe = rm.Sensor(rm.Kind.PROBE, 0, 0.0, 0.0)
    v = scratched.vector(probe)
    assert np.angle(v) == pytest.approx(0.3 - math.pi / 2)  # the spot is under the probe when φ = its angle - 90°
    w = rm.SCRATCH_WIDTH
    assert abs(v) == pytest.approx(2e-6 * w * math.sqrt(2 / math.pi) * math.exp(-0.5 * w * w), rel=1e-6)  # its 1X part


def test_compensation_and_integration():
    V = np.array([[1 + 1j, 2.0], [3j, 1.0]])
    assert rm.compensate(V, V[0]) == pytest.approx(np.array([[0, 0], [3j - 1 - 1j, -1.0]]))
    rpm = np.array([600.0, 1200.0])
    D = rm.integrate(V, rpm)
    assert D * 1j * (rpm * RPM)[:, None] == pytest.approx(V)


def sine(V, w=100.0, seconds=10.0, fs=4800.0, phase0=0.3):
    t = np.arange(0.0, seconds, 1 / fs)
    ph = w * t + phase0
    return t, ph, np.full(t.size, w), (V[None, :] * np.exp(1j * ph)[:, None]).real


def feed(tracker, chunks, *arrays):
    out = []
    n = arrays[0].size
    for k in range(0, n, chunks):
        out += tracker.feed(*(a[k : k + chunks] for a in arrays))
    return out


def test_both_trackers_read_a_steady_sine():
    V = np.array([3e-6 * np.exp(0.7j), 1e-6 * np.exp(-2j)])
    t, ph, w, s = sine(V)
    revs = feed(rm.Revolutions(2), 777, ph, w, s)
    assert len(revs) == math.floor((ph[-1]) / math.tau) - 1  # the first revolution, under way, is skipped
    assert all(np.abs(v - V).max() < 1e-9 for _, v in revs)
    assert revs[0][0] == pytest.approx(100.0)
    band = feed(rm.BandFilter(1.0, V), 777, t, ph, w, s)
    assert np.abs(band[-1][1] - V).max() < 0.002 * abs(V[0])  # what's left: its 2X ripple, filtered
    ripple = feed(rm.BandFilter(0.2, V), 777, t, ph, w, s)  # wider: the 2X ripple through, ~V*/(1 + (2Ωτ)²)
    tau = 0.2 / rm.SETTLE_TAUS
    assert np.abs(ripple[-1][1] - V).max() < 1.1 * abs(V[0]) / (1 + (200 * tau) ** 2)


def test_the_band_filters_settling_time():
    """From nothing to a steady 1X: within 2 % after its settling time (bar the 2X ripple), not before."""
    V = np.array([1.0 + 0j])
    t, ph, w, s = sine(V, w=600.0, seconds=3.0, fs=48000.0)
    f = rm.BandFilter(1.0, np.zeros(1))
    out = feed(f, 5000, t, ph, w, s)
    tm = np.array([(math.floor(0.3 / math.tau) + 1 + i) * math.tau / 600.0 - 0.3 / 600.0 for i in range(len(out))])
    err = np.array([abs(v[0] - 1.0) for _, v in out])
    assert err[tm < 0.95].min() > 0.02
    assert err[tm > 1.02].max() < 0.02
    assert f.bandwidth == pytest.approx(math.sqrt(math.sqrt(2) - 1) * rm.SETTLE_TAUS / math.tau)


def test_the_opening_rotor_can_be_measured():
    c = rm.compatibility(OPENING_ROTOR, 6000.0)
    assert c.ok
    assert [round(x.rpm) for x in c.criticals][:2] == [2584, 2878]  # the split critical
    assert c.slow_roll == rm.SLOW_ROLL_MAX


@pytest.mark.parametrize(
    ("rotor", "why"),
    [
        (FREE, "bearings"),
        (UNIFORM, "criticals"),  # pinned ends: its first critical is above 6000 rpm
        (dataclasses.replace(MAGNETS, internal=5e-3), "onset"),
    ],
    ids=["no bearings", "no critical", "unstable"],
)
def test_rotors_that_cant_be_measured_say_why(rotor, why):
    c = rm.compatibility(rotor, 6000.0)
    assert not c.ok
    if why == "bearings":
        assert not c.bearings
    elif why == "criticals":
        assert not c.criticals
    else:
        assert c.onset is not None


def test_a_rotor_that_cant_be_worked_out():
    c = rm.compatibility(Rotor(sections=(), bearings=OPENING_ROTOR.bearings), 6000.0)
    assert c.error and not c.ok


def test_unbalance_load_is_the_steady_responses():
    a = assemble(OPENING_ROTOR)
    rpm = np.array([2000.0])
    assert steady_response(a, rpm, unbalance_load(OPENING_ROTOR)) == pytest.approx(unbalance_response(a, rpm))


# ------------------------------------------------------------------ a single mode
@pytest.mark.parametrize("rpm, zeta", [(3000.0, 0.02), (1500.0, 0.01), (6000.0, 0.05)])
def test_a_single_mode_has_the_one_critical_asked_for(rpm, zeta):
    r = rm.one_mode(rpm, zeta)
    wn, z = rm._bounce(assemble(r))
    assert wn / RPM == pytest.approx(rpm, rel=1e-6) and z == pytest.approx(zeta, rel=1e-6)
    c = rm.compatibility(r, 2.5 * rpm)
    assert c.ok and len(c.criticals) == 1  # no forward conical critical, the shaft's bending far above
    assert c.criticals[0].rpm == pytest.approx(rpm, rel=2e-3) and c.criticals[0].zeta == pytest.approx(zeta, rel=1e-2)


@pytest.mark.parametrize("unbalance", [True, False])
def test_a_single_modes_unbalance_or_constant_force_peaks_at_its_size(unbalance):
    r = rm.one_mode(3000.0, 0.02, unbalance)
    assert bool(r.discs[0].unbalance) is unbalance
    push = 0.0 if unbalance else rm.push_size(r, 0.02)
    s = rm.sensors(r, (rm.XY,) * 2)
    rpm = np.linspace(30.0, 6000.0, 2000)
    V = rm.steady_vectors(assemble(r), s, rpm, rm.Bow(), push)
    assert np.abs(V[:, 0]).max() == pytest.approx(rm.ONE_MODE_PEAK, rel=0.02)
    assert np.abs(V[:, 0]) == pytest.approx(np.abs(V[:, 1]), rel=1e-6)  # isotropic: up and sideways alike
    low = abs(V[0, 0])  # far below the critical: an unbalance's Ω² fades, a constant force's static deflection
    static = push / sum(b.kxx for b in r.bearings)
    assert low == pytest.approx(static if push else 0.0, rel=0.01, abs=1e-9)
