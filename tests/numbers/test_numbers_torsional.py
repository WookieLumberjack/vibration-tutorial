"""The numbers `theory/torsional.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import dataclasses
import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_torsional_worked_example():
    """The Torsional vibration page's worked example: the motor and fan's mode, node and Holzer check, its damping,
    the 2× critical and the torque there and at the running speed, a softer coupling, the motor's start and
    running point; and the geared compressor's mesh mode."""

    from vib_tutorial.core.torsional import (
        COMPRESSOR,
        FAN,
        criticals,
        forced_response,
        modes,
        natural_hz,
        separation,
    )
    from vib_tutorial.core.torsional_startup import FAN_START, running_torques, steady_speed
    from vib_tutorial.course.torsional_figures import node_fraction

    w2 = 180_000 * 12 / 20
    assert w2 == pytest.approx(108_000)
    assert math.sqrt(w2) == pytest.approx(quoted("torsional", "328.6"), abs=0.05)
    mode = modes(FAN)[0]
    assert mode.freq_hz == pytest.approx(quoted("torsional", "52.3"), abs=0.05)
    assert mode.shape == pytest.approx([1.0, -quoted("torsional", "0.2")])
    assert node_fraction() == pytest.approx(10 / 12)
    assert 100 * node_fraction() == pytest.approx(quoted("torsional", "83 %"), abs=0.5)
    assert 2 * w2 == pytest.approx(216_000) and 216_000 / 180_000 == pytest.approx(quoted("torsional", "1.2"))
    assert 2 * w2 + 10 * w2 * (1 - 1.2) == pytest.approx(0.0, abs=1e-9)

    assert mode.zeta == pytest.approx(quoted("torsional", "0.0183"), abs=5e-5)
    assert 1 / (2 * mode.zeta) == pytest.approx(quoted("torsional", "27.3"), abs=0.05)

    # On the drive at 1480 rpm: the running torque, the slip, the motor's and the load's damping, the mode's ζ
    from vib_tutorial.core.torsional_run import TrainSimulator, drag, steady_slip
    from vib_tutorial.core.torsional_startup import StartUp
    from vib_tutorial.course import torsional_trials as course
    from vib_tutorial.course.torsional_figures import DRIVE, drive_point

    assert course.motor_for(course.FAN_NAME, course.MotorKind.DRIVE) == DRIVE
    assert course.DRIVES[course.FAN_NAME].load == 300.0 == FAN_START.load
    ws = DRIVE.sync_speed
    assert ws == pytest.approx(quoted("torsional", "157.1"), abs=0.05)
    om = 1480 * 2 * math.pi / 60
    assert om == pytest.approx(quoted("torsional", "155.0"), abs=0.05)
    assert 300 * (1480 / 1500) ** 2 == pytest.approx(292, abs=0.5) and 2 * om == pytest.approx(310, abs=0.5)
    need = drag(FAN, StartUp(DRIVE, 300.0), om)
    assert need == pytest.approx(602, abs=0.5)
    r = 1600 / 602
    assert r == pytest.approx(quoted("torsional", "2.658"), abs=5e-4)
    s, sync, torque, c_e = drive_point()
    assert s == pytest.approx(steady_slip(FAN, DRIVE, 300.0, om))
    assert 0.2 * (r - math.sqrt(r**2 - 1)) == pytest.approx(quoted("torsional", "0.0391"), abs=5e-5)
    assert s == pytest.approx(0.0391, abs=5e-5) and torque == pytest.approx(602, abs=0.5)
    assert 0.0391 * 1500 == pytest.approx(59, abs=0.5) and s * 1500 == pytest.approx(59, abs=0.5)
    assert sync == pytest.approx(1539, abs=0.5)
    assert quoted("torsional", "0.04") == pytest.approx(0.2**2)
    assert c_e == pytest.approx(quoted("torsional", "90.9"), abs=0.05)
    assert 2 * 1600 * 0.2 * (0.04 - 0.0391**2) / (157.1 * (0.0391**2 + 0.04) ** 2) == pytest.approx(90.9, abs=0.1)
    assert 2 * 1600 / (0.2 * 157.1) == pytest.approx(102, abs=0.5)
    c_load = 2 * 300 * 155.0 / 157.1**2
    assert c_load == pytest.approx(quoted("torsional", "3.77"), abs=5e-3)
    sim = TrainSimulator(FAN, DRIVE, 300.0, 1480.0)
    damped = sim.damped(1480.0)
    assert damped.discs[0].damping == pytest.approx(c_e) and damped.discs[1].damping == pytest.approx(
        2 + 3.77, abs=5e-3
    )
    assert 20 * 1.2**2 == pytest.approx(quoted("torsional", "28.8"))
    assert (2 + 3.77) * 0.2**2 == pytest.approx(quoted("torsional", "0.23"), abs=5e-3)
    assert 28.8 + 90.9 + 0.23 == pytest.approx(quoted("torsional", "119.9"), abs=0.05)
    assert 2 + 10 * 0.2**2 == pytest.approx(quoted("torsional", "2.4"))
    zeta = modes(damped)[0].zeta
    assert 119.9 / (2 * 328.6 * 2.4) == pytest.approx(quoted("torsional", "0.0760"), abs=5e-5)
    assert zeta == pytest.approx(0.0760, abs=5e-5)
    assert c_e / 119.9 == pytest.approx(0.75, abs=0.02)  # three quarters
    assert zeta / mode.zeta == pytest.approx(4, abs=0.25)  # the takeaway's four times

    crit = criticals(FAN, 3600)[0]
    assert (crit.order, crit.rpm) == pytest.approx((2.0, 1569), abs=0.5)
    assert 60 * 52.3 / 2 == pytest.approx(1569, abs=0.5)
    assert 100 * separation(crit.rpm, 1480) == pytest.approx(quoted("torsional", "6.0 %"), abs=0.05)
    from vib_tutorial.course.torsional_trials import MARGIN

    assert MARGIN == quoted("torsional", "10 %")
    assert 100 * separation(crit.rpm, 1480) < MARGIN  # API 617's band: inside it

    assert 50 * 2 / 12 == pytest.approx(quoted("torsional", "8.33"), abs=5e-3)
    at_crit = sim.damped(1569.0)
    z_crit = modes(at_crit)[0].zeta
    assert z_crit == pytest.approx(quoted("torsional", "0.0747"), abs=5e-5)
    assert 1 / (2 * 0.0747) == pytest.approx(quoted("torsional", "6.69"), abs=5e-3)
    assert 8.33 * 6.69 == pytest.approx(quoted("torsional", "55.7"), abs=0.05)
    assert forced_response(at_crit, np.array([1569.0])).total()[0, 0] == pytest.approx(
        quoted("torsional", "56.3"), abs=0.05
    )
    assert 8.33 * 27.3 == pytest.approx(227, abs=0.5)
    r = 2 * 1480 / 60 / mode.freq_hz
    assert 2 * 1480 / 60 == pytest.approx(quoted("torsional", "49.3"), abs=0.05)
    assert r == pytest.approx(quoted("torsional", "0.943"), abs=5e-4)
    assert 8.33 / math.sqrt((1 - 0.943**2) ** 2 + (2 * 0.0760 * 0.943) ** 2) == pytest.approx(
        quoted("torsional", "46.0"), abs=0.05
    )
    assert forced_response(damped, np.array([1480.0])).total()[0, 0] == pytest.approx(
        quoted("torsional", "47.0"), abs=0.05
    )
    assert 1 - MARGIN / 100 == pytest.approx(quoted("torsional", "0.9"))
    assert 0.9 * 49.3 == pytest.approx(quoted("torsional", "44.4"), abs=0.05)
    assert (2 * math.pi * 44.4) ** 2 * 20 / 12 / 1000 == pytest.approx(130, abs=0.5)

    motor = FAN_START.motor
    assert motor.sync_rpm == pytest.approx(1500)
    assert motor.cage(1.0)[0] == pytest.approx(615, abs=0.5)
    assert 1 + motor.breakdown_slip**2 == pytest.approx(quoted("torsional", "1.04"))
    assert 2 * 1600 * 0.2 / 1.04 == pytest.approx(615, abs=0.5)
    w = steady_speed(FAN, FAN_START)
    assert 60 * w / (2 * math.pi) == pytest.approx(1444, abs=0.5)
    assert 100 * (1 - w / motor.sync_speed) == pytest.approx(quoted("torsional", "3.75 %"), abs=5e-3)
    assert running_torques(FAN, FAN_START)[0] == pytest.approx(580, abs=0.5)

    mesh = COMPRESSOR.links[1]
    assert COMPRESSOR.discs[2].inertia == quoted("torsional", "0.05") and mesh.base_radius == quoted("torsional", "0.3")
    assert mesh.base_radius * mesh.teeth_out / mesh.teeth_in == pytest.approx(
        quoted("torsional", "0.075")
    )  # the pinion's
    assert 3 / 4**2 == pytest.approx(quoted("torsional", "0.1875"))
    assert 2e9 * 0.075**2 / 1e7 == pytest.approx(quoted("torsional", "1.125"))
    assert 0.05 + 0.1875 == pytest.approx(quoted("torsional", "0.2375"))
    w2_mesh = 1.125e7 * 0.2375 / (0.05 * 0.1875)
    assert w2_mesh / 1e8 == pytest.approx(quoted("torsional", "2.85"), rel=5e-3)
    assert math.sqrt(w2_mesh) / (2 * math.pi) == pytest.approx(2687, abs=0.5)
    assert natural_hz(COMPRESSOR)[2] == pytest.approx(2688, abs=0.5)
    tooth = next(c for c in criticals(COMPRESSOR, 1800) if c.mode == 2)
    assert (tooth.order, tooth.rpm) == pytest.approx((120, 1344), abs=0.5)


def _run(live, until):
    while live.t < until - 1e-9:
        live.advance(min(1 / 60, until - live.t))


def _note(name):
    from vib_tutorial.course.torsional_trials import TRIALS

    t = next(t for t in TRIALS if t.name == name)
    return t, t.note + (t.predict.prompt + " ".join(t.predict.choices) if t.predict else "")


def test_torsional_trials_closed_forms():
    """The trials' numbers that come straight from the train: modes, criticals, the predictions' cases."""
    import dataclasses

    from vib_tutorial.core.torsional import COMPRESSOR, FAN, GENSET, modes

    _, note = _note("Run up through a critical")
    f = modes(FAN)[0].freq_hz
    assert f"{f:.1f}" == "52.3" and "52.3 Hz" in note and f"{30 * f:.0f}" == "1569" and "1569 rpm" in note
    soft = modes(FAN.with_link(0, dataclasses.replace(FAN.links[0], stiffness=4.5e4)))[0].freq_hz
    assert f"{30 * soft:.0f}" == "785" and "785 rpm" in note
    _, note = _note("A softer coupling, as it runs")
    half = modes(FAN.with_link(0, dataclasses.replace(FAN.links[0], stiffness=9e4)))[0].freq_hz
    assert f"{half:.1f}" == "37.0" and "37.0 Hz" in note and f"{30 * half:.0f}" == "1110" and "1110 rpm" in note
    assert f"{2 * 1480 / 60:.1f}" == "49.3" and "49.3 Hz" in note
    _, note = _note("Twist it by hand")
    heavy = modes(FAN.with_disc(1, dataclasses.replace(FAN.discs[1], inertia=20.0)))[0].freq_hz
    assert f"{heavy:.1f}" == "50.1"  # the prediction's why
    assert f"{modes(FAN)[0].zeta:.3f}" == "0.018" and "0.018" in note
    _, note = _note("The gears' own mode")
    ms = [m.freq_hz for m in modes(COMPRESSOR)]
    assert [f"{m:.1f}" for m in ms[:2]] == ["38.9", "83.1"] and "38.9" in note and "83.1" in note
    assert f"{ms[2]:.0f}" == "2688" and f"{60 * ms[2] / 120:.0f}" == "1344" and "1344 rpm" in note
    _, note = _note("A synchronous start")
    assert f"{60 * (1 - ms[1] / 100) * 1500 / 60:.0f}" == "254" and f"{(1 - ms[0] / 100) * 1500:.0f}" == "916"
    assert "254 rpm" in note and "916 rpm" in note
    _, note = _note("The diesel's firing")
    g = modes(GENSET)[0].freq_hz
    assert f"{g:.1f}" == "18.9" and f"{60 * g / 6:.0f}" == "189" and f"{60 * g / 3:.0f}" == "378"
    stiff = modes(GENSET.with_link(7, dataclasses.replace(GENSET.links[7], stiffness=4e5)))[0].freq_hz
    assert f"{stiff:.1f}" == "37.4" and f"{20 * stiff:.0f}" == "748"


@pytest.mark.slow
def test_torsional_trials_runs():
    """The trials' numbers measured from the live run: each trial's setup, run as the page runs it."""
    from vib_tutorial.core.torsional import modes
    from vib_tutorial.view_models import torsional as view
    from vib_tutorial.view_models.live_train import LiveTrain

    def live(t):
        return LiveTrain(t.drive_train(), t.drive_motor(), t.load, t.rpm)

    t, note = _note("Twist it by hand")
    lt = live(t)
    _run(lt, 9.0)
    assert f"{modes(lt.sim.damped())[0].zeta:.3f}" == "0.076" and "0.076" in note

    t, note = _note("Run up through a critical")
    lt = live(t)
    _run(lt, 11.0)
    tr = view.traces(lt, 0)[0]
    peak = float(tr.swing.max())
    assert f"{peak:.0f}" == "61" and "about 61 N·m" in note
    assert f"{peak / tr.swing[-1]:.1f}" == "2.6" and "two and a half times" in note

    t, note = _note("A softer coupling, as it runs")
    lt = live(t)
    _run(lt, 12.0)
    assert f"{lt.tracker.points[-1].swing[0, 0]:.0f}" == "47" and "±47 N·m" in note
    assert "carries 603 N·m, swinging ±47 N·m" in view.readout(lt, 0)  # the worked example's readout, the defaults
    lt.set_train(lt.train.with_link(0, dataclasses.replace(lt.train.links[0], stiffness=9e4)))
    _run(lt, 16.0)
    assert f"{lt.tracker.points[-1].swing[0, 0]:.0f}" == "10" and "±10 N·m" in note

    t, note = _note("Direct on line")
    lt = live(t)
    _run(lt, 4.0)
    y = lt.record.y[: lt.record.size]
    k = int(np.argmax(y[:, lt.col["high0"]]))
    assert f"{y[k, lt.col['high0']] / 1000:.1f}" == "6.0" and f"{lt.record.t[k]:.2f}" == "0.07"
    running = float(np.mean(y[-500:, lt.col["link0"]]))
    assert f"{running:.0f}" == "580" and f"{lt.sim.rpm:.0f}" == "1444" and "580 N·m" in note and "1444 rpm" in note
    assert round(y[k, lt.col["high0"]] / running) == 10 and "10 times" in note

    t, note = _note("Damping at a critical")
    for c, swing, zeta in ((20.0, "56", "0.075"), (40.0, "45", "0.093")):
        train = t.drive_train().with_link(0, dataclasses.replace(t.drive_train().links[0], damping=c))
        lt = LiveTrain(train, t.drive_motor(), t.load, t.rpm)
        _run(lt, 14.0)
        p = lt.tracker.points[-1]
        assert f"{p.swing[0, 0]:.0f}" == swing and f"±{swing} N·m" in note
        z = modes(lt.sim.damped())[0].zeta
        assert f"{z:.3f}" == zeta and zeta in note
        if c == 20.0:
            static = 50 * 2 / 12
            assert f"{static:.2f}" == "8.33" and f"{p.swing[0, 0] / static:.1f}" == "6.8" and "6.8 times" in note
            assert f"{1 / (2 * z):.1f}" == "6.7" and "1/2<m>ζ</m> = 6.7" in note

    t, note = _note("The gears' own mode")
    lt = live(t)
    _run(lt, 10.0)
    p = lt.tracker.points[-1]
    assert f"{p.swing[1, 1] / 1000:.1f}" == "7.1" and "±7.1 kN·m" in note
    steady = float(np.mean(lt.record.window(0.5)[1][:, lt.col["link1"]]))
    assert f"{steady / 1000:.1f}" == "2.0" and "2.0 kN·m" in note

    t, note = _note("A synchronous start")
    lt = live(t)
    _run(lt, 4.0)
    y = lt.record.y[: lt.record.size]
    peak = np.maximum(np.abs(y[:, lt.col["high0"]]), np.abs(y[:, lt.col["low0"]])).max()
    assert f"{peak / 1000:.1f}" == "11.5" and "11.5 kN·m" in note and lt.sim.field_on

    t, note = _note("The diesel's firing")
    lt = live(t)
    _run(lt, 6.0)
    tr = view.traces(lt, 7)[0]
    i = int(np.argmax(tr.swing))
    assert 6500 <= tr.swing[i] <= 7500 and 378 < tr.rpm[i] < 420 and "about 7 kN·m just after 378 rpm" in note
    assert round(tr.swing[i] / tr.swing[-1]) == 6 and "six times" in note
