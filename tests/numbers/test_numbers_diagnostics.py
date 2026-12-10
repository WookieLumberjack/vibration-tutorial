"""The numbers `theory/diagnostics.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call). The trials'
are the live machine's, loaded as the page loads them (`test_diagnostics_trials`)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_diagnostics_steady_model():
    """The steady model's numbers the notes quote (`core/diagnostics.Machine`, `record`, `RunUp`)."""
    from dataclasses import replace

    from vib_tutorial.core.diagnostics import (
        BearingFault,
        GearFault,
        Machine,
        RunUp,
        amplitude_spectrum,
        band_pass,
        cepstrum,
        envelope_spectrum,
        kurtosis,
        line_amplitude,
        order_map,
        order_track,
        run_up,
        sidebands,
    )

    band = (2550.0, 3450.0)
    m = Machine(speed=1797 / 60)
    assert m.mesh_hz == pytest.approx(quoted("diagnostics", "808.65"))
    healthy = record_of(m)
    assert kurtosis(healthy.x) == pytest.approx(quoted("diagnostics", "2.40"), abs=0.005)
    _, c = cepstrum(healthy.x, healthy.fs)
    at = round(healthy.fs / m.speed)
    assert c[at - 2 : at + 3].max() == pytest.approx(0.027, abs=5e-4)

    ecc = replace(m, gear=GearFault.ECCENTRIC)
    s = amplitude_spectrum(record_of(ecc).x, healthy.fs)
    _, a = sidebands(s.freqs, s.amplitude, m.mesh_hz, m.speed, 1)
    assert (a[2], a[0], a[1]) == pytest.approx((0.23, 0.08, quoted("diagnostics", "1.0")), abs=0.005)

    crack = record_of(replace(m, gear=GearFault.CRACK))
    s = amplitude_spectrum(crack.x, crack.fs)
    _, a = sidebands(s.freqs, s.amplitude, m.mesh_hz, m.speed, 6)
    assert np.delete(a, 6) == pytest.approx(0.042, abs=0.006)
    _q, c = cepstrum(crack.x, crack.fs)
    assert 1e3 / m.speed == pytest.approx(33.4, abs=0.05)
    assert c[at - 2 : at + 3].max() == pytest.approx(0.12, abs=0.005)

    noisy = replace(m, noise=1.0)
    f = noisy.bearing.frequencies(m.speed)
    assert (f["BPFO"] / m.speed, f["BPFO"], f["BPFI"], 2 * f["BSF"], f["FTF"]) == pytest.approx(
        (
            quoted("diagnostics", "3.585"),
            quoted("diagnostics", "107.4"),
            quoted("diagnostics", "162.2"),
            quoted("diagnostics", "141.2"),
            11.9,
        ),
        abs=0.05,
    )
    outer = replace(noisy, bearing_fault=BearingFault.OUTER)
    r = record_of(outer)
    s = amplitude_spectrum(r.x, r.fs)
    d = outer.defect_hz()
    assert line_amplitude(s.freqs, s.amplitude, d) == pytest.approx(0.049, abs=5e-4)
    assert np.median(s.amplitude[(s.freqs > 50) & (s.freqs < 700)]) == pytest.approx(0.043, abs=5e-4)
    assert (kurtosis(r.x), kurtosis(band_pass(r.x, r.fs, band))) == pytest.approx((3.1, 5.6), abs=0.05)
    e = envelope_spectrum(r.x, r.fs, band)
    assert [line_amplitude(e.freqs, e.amplitude, h * d) for h in (1, 2, 3)] == pytest.approx(
        [0.45, 0.34, 0.23], abs=0.005
    )
    assert np.median(e.amplitude[(e.freqs > 20) & (e.freqs < 500)]) < 0.045
    for fault, (centre, lower, upper) in (
        (BearingFault.INNER, (0.31, 0.16, 0.13)),
        (BearingFault.BALL, (0.29, 0.14, 0.135)),
    ):
        mm = replace(noisy, bearing_fault=fault)
        r = record_of(mm)
        e = envelope_spectrum(r.x, r.fs, band)
        d, fm = mm.defect_hz(), mm.modulation_hz()
        assert [line_amplitude(e.freqs, e.amplitude, v) for v in (d, d - fm, d + fm)] == pytest.approx(
            [centre, lower, upper], abs=0.005
        )

    slow, fast = RunUp(), RunUp(duration=4.0)
    fine = np.linspace(slow.start, slow.end, 2000)
    steady = slow.steady(1, fine)
    assert (steady.max(), 60 * fine[steady.argmax()]) == pytest.approx((211, 2406), abs=1)
    om = order_map(run_up(slow))
    one, two = order_track(om, 1), order_track(om, 2)
    assert (one.max(), 60 * om.speed[one.argmax()]) == pytest.approx((209, 2445), abs=1)
    assert 60 * om.speed[two.argmax()] == pytest.approx(1220, abs=5)
    assert (two.max(), slow.steady(2, fine).max()) == pytest.approx((28.5, 33.3), abs=0.05)
    om = order_map(run_up(fast))
    one = order_track(om, 1)
    assert (one.max(), 60 * om.speed[one.argmax()]) == pytest.approx((179, 2531), abs=1)
    assert 1 - one.max() / steady.max() == pytest.approx(quoted("diagnostics", "0.15"), abs=0.005)
    sweep = 2 * slow.zeta * slow.mode / ((fast.end - fast.start) / fast.duration)
    assert (sweep, sweep * slow.mode) == pytest.approx(
        (quoted("diagnostics", "0.16"), quoted("diagnostics", "6.4")), abs=0.005
    )


def record_of(machine):
    from vib_tutorial.core.diagnostics import record

    return record(machine)


def test_diagnostics_worked_example():
    """Machinery diagnostics: the healthy gearbox, the bearing's frequencies, the sidebands, severity and TSA."""
    from vib_tutorial.core import diagnostics as dg

    m = dg.Machine()
    assert (m.speed, m.teeth, round(m.mesh_hz, 2)) == (quoted("diagnostics", "29.95"), 27, 808.65)
    assert (round(2 * m.mesh_hz, 1), round(3 * m.mesh_hz, 2)) == (
        quoted("diagnostics", "1617.3"),
        quoted("diagnostics", "2425.95"),
    )
    assert (dg.FS, dg.DURATION, dg.FS / dg.BLOCK) == (20480.0, 4.0, quoted("diagnostics", "2.5"))
    rec = dg.record(m)
    assert dg.SHAFT == (quoted("diagnostics", "0.3"), quoted("diagnostics", "0.1")) and dg.MESH_HARMONICS == (
        1.0,
        quoted("diagnostics", "0.4"),
        0.15,
    )  # the model's
    assert m.noise == quoted("diagnostics", "0.2") and m.zeta == quoted("diagnostics", "0.05")
    sp = dg.amplitude_spectrum(rec.x, rec.fs)
    read = [round(dg.line_amplitude(sp.freqs, sp.amplitude, f), 3) for f in (m.speed, 2 * m.speed)]
    read += [round(dg.line_amplitude(sp.freqs, sp.amplitude, h * m.mesh_hz), 3) for h in (1, 2, 3)]
    assert read == [
        quoted("diagnostics", "0.301"),
        quoted("diagnostics", "0.102"),
        quoted("diagnostics", "1.001"),
        quoted("diagnostics", "0.399"),
        quoted("diagnostics", "0.149"),
    ]
    assert round(dg.kurtosis(rec.x), 2) == quoted("diagnostics", "2.4")
    # The 6205's frequencies, from rolling without slip.
    b = m.bearing
    rb = b.ball / b.pitch
    assert (b.balls, b.contact_deg, round(rb, 4)) == (9, 0.0, quoted("diagnostics", "0.2034"))
    assert (b.ball * 1e3, b.pitch * 1e3) == pytest.approx(
        (quoted("diagnostics", "7.94"), quoted("diagnostics", "39.04"))
    )
    f = b.frequencies(m.speed)
    assert (round(f["FTF"], 2), round(f["BPFO"], 1), round(f["BPFI"], 1), round(2 * f["BSF"], 1)) == (
        quoted("diagnostics", "11.93"),
        107.4,
        162.2,
        141.2,
    )
    assert (round(f["BPFO"] / m.speed, 3), round(f["BPFI"] / m.speed, 3)) == (3.585, quoted("diagnostics", "5.415"))
    assert f["BPFO"] + f["BPFI"] == pytest.approx(b.balls * m.speed)
    # An eccentric pinion: sidebands (s ± β)/2 beside the unit mesh line.
    s, beta = m.gear_severity, 0.5 * m.gear_severity
    assert (s, beta) == (quoted("diagnostics", "0.3"), 0.15) and (
        round((s + beta) / 2, 3),
        round((s - beta) / 2, 3),
    ) == (quoted("diagnostics", "0.225"), quoted("diagnostics", "0.075"))
    e = dg.Machine(gear=dg.GearFault.ECCENTRIC)
    r2 = dg.record(e)
    s2 = dg.amplitude_spectrum(r2.x, r2.fs)
    lines = [round(dg.line_amplitude(s2.freqs, s2.amplitude, e.mesh_hz + k * e.speed), 3) for k in (-1, 0, 1)]
    assert lines == [quoted("diagnostics", "0.076"), quoted("diagnostics", "0.995"), quoted("diagnostics", "0.226")]
    # The envelope's band: the resonance's half-power band, and about 3ζ either side.
    assert (round(2 * m.zeta * m.resonance), round(3 * m.zeta * m.resonance)) == (300, 450)
    # Severity: each line's RMS velocity, the noise's over 10–1000 Hz, and the total.
    rms = [a / (2 * math.pi * fq) / math.sqrt(2) * 1e3 for a, fq in ((0.3, m.speed), (0.1, 2 * m.speed))]
    rms += [a / (2 * math.pi * h * m.mesh_hz) / math.sqrt(2) * 1e3 for h, a in zip((1, 2, 3), dg.MESH_HARMONICS)]
    assert round(0.3 / (2 * math.pi * m.speed) * 1e3, 3) == quoted("diagnostics", "1.594")
    assert [round(v, 3) for v in rms] == [
        quoted("diagnostics", "1.127"),
        quoted("diagnostics", "0.188"),
        quoted("diagnostics", "0.139"),
        quoted("diagnostics", "0.028"),
        quoted("diagnostics", "0.007"),
    ]
    noise = math.sqrt(m.noise**2 / (dg.FS / 2) / (4 * math.pi**2) * (1 / 10 - 1 / 1000)) * 1e3
    assert round(noise, 3) == quoted("diagnostics", "0.099")
    assert round(math.sqrt(sum(v * v for v in rms) + noise**2), 2) == quoted("diagnostics", "1.16")
    assert 1.16 < quoted("diagnostics", "1.4")  # zone A (ISO 20816-3's A/B boundary on a rigid support)
    assert round(0.25 * quoted("diagnostics", "2.8"), 1) == quoted("diagnostics", "0.7")  # a significant change
    t = np.linspace(0, 1, 100_000, endpoint=False)
    assert dg.kurtosis(np.sin(2 * math.pi * 50 * t)) == pytest.approx(
        quoted("diagnostics", "1.5"), abs=1e-3
    )  # a sine's
    # Time-synchronous averaging over the record's whole revolutions.
    revs = int(dg.DURATION * m.speed)
    assert (revs, round(math.sqrt(revs), 1), round(m.noise / math.sqrt(revs), 3)) == (
        119,
        quoted("diagnostics", "10.9"),
        quoted("diagnostics", "0.018"),
    )
    # The run-up: Q, the half-power band, and how many of the mode's cycles the 1X spends crossing it.
    run = dg.RunUp()
    assert (run.mode, run.zeta, round(1 / (2 * run.zeta), 1), round(2 * run.zeta * run.mode, 1)) == (
        40.0,
        quoted("diagnostics", "0.03"),
        quoted("diagnostics", "16.7"),
        quoted("diagnostics", "2.4"),
    )
    for seconds, crossing, cycles in ((20.0, quoted("diagnostics", "0.8"), 32.0), (4.0, 0.16, 6.4)):
        rate = (run.end - run.start) / seconds
        assert (
            round(quoted("diagnostics", "2.4") / rate, 2),
            round(quoted("diagnostics", "2.4") / rate * run.mode, 1),
        ) == (crossing, cycles)
    assert (dg.PER_REV // 2, dg.REVS) == (16, 8)


def _loaded(trial):
    """The live machine as the page loads `trial`: from rest, heading for its speed, its run-up queued."""
    from vib_tutorial.course.diagnostics_trials import RAMP, TRIP
    from vib_tutorial.view_models.live_machine import LiveMachine

    m = LiveMachine(trial.shaft, trial.casing())
    m.trip = TRIP
    m.set_ramp(RAMP)
    m.set_speed(trial.rpm)
    if trial.run:
        m.queue_run_up(trial.run_to, trial.run_s)
    return m


def _run(m, until):
    while m.t < until - 0.5 * m.sim.step_size() and not m.tripped:
        m.advance(min(1 / 60, until - m.t))
    return m


@pytest.mark.slow
def test_diagnostics_trials():
    """Each trial's note, on the live machine as the page runs it."""
    from vib_tutorial.core import diagnostics as dg
    from vib_tutorial.core.rotor_modes import campbell
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.course.diagnostics_trials import TRIALS
    from vib_tutorial.view_models.live_machine import ShaftFault, shaft_system

    band = (2550.0, 3450.0)
    shaft = 1797 / 60
    assert round(shaft, 2) == 29.95 and round(27 * shaft, 2) == 808.65
    healthy = _run(_loaded(TRIALS[0]), 6.0)
    assert round(healthy.kurtosis(), 1) == 2.5
    _q, c = healthy.cepstrum()
    at = round(dg.FS / shaft)
    assert round(float(c[at - 2 : at + 3].max()), 3) == 0.025
    assert round(2 * 27 * shaft) == 1617 and round(27 * 2 * shaft, 1) == 1617.3  # the prediction's answer

    ecc = _run(_loaded(TRIALS[1]), 6.0).spectrum()
    _, a = dg.sidebands(ecc.freqs, ecc.amplitude, 27 * shaft, shaft, 1)
    assert (a[2], a[0], a[1]) == pytest.approx((0.23, 0.08, 1.0), abs=0.01)

    crack = _run(_loaded(TRIALS[2]), 6.0)
    s = crack.spectrum()
    _, a = dg.sidebands(s.freqs, s.amplitude, 27 * shaft, shaft, 6)
    assert np.delete(a, 6) == pytest.approx(0.04, abs=0.01)
    _, c = crack.cepstrum()
    assert (round(1e3 / shaft, 1), round(float(c[at - 2 : at + 3].max()), 2)) == (33.4, 0.12)

    outer = _run(_loaded(TRIALS[3]), 6.0)
    f = outer.casing.bearing.frequencies(shaft)
    bpfo = f["BPFO"]
    assert (round(bpfo / shaft, 3), round(bpfo, 1), round(3.585 * 50)) == (3.585, 107.4, 179)
    s, e = outer.spectrum(), outer.envelope_spectrum(band)
    plain, floor = (
        dg.line_amplitude(s.freqs, s.amplitude, bpfo),
        np.median(s.amplitude[(s.freqs > 50) & (s.freqs < 700)]),
    )
    assert (plain, floor) == pytest.approx((0.057, 0.042), abs=0.001)
    assert (outer.kurtosis(), outer.kurtosis(band)) == pytest.approx((3.0, 5.5), abs=(0.2))
    assert [dg.line_amplitude(e.freqs, e.amplitude, h * bpfo) for h in (1, 2, 3)] == pytest.approx(
        [0.45, 0.34, 0.24], abs=0.005
    )
    assert np.median(e.amplitude[(e.freqs > 20) & (e.freqs < 500)]) < 0.045

    inner = _run(_loaded(TRIALS[4]), 6.0)
    e = inner.envelope_spectrum(band)
    _, a = dg.sidebands(e.freqs, e.amplitude, f["BPFI"], shaft, 1)
    assert round(f["BPFI"], 1) == 162.2 and a == pytest.approx([0.16, 0.32, 0.13], abs=0.005)
    assert round(f["FTF"], 1) == 11.9  # the prediction's ball, riding with the cage

    run = _run(_loaded(TRIALS[5]), 24.0)
    om = dg.order_map(run.run_record(), per_rev=64)
    one, two = dg.order_track(om, 1), dg.order_track(om, 2)
    fine = np.linspace(10.0, 70.0, 3000)
    s1, s2 = run.casing.steady(1, fine), run.casing.steady(2, fine)
    assert (round(float(one.max()), 1), round(float(om.speed[one.argmax()] * 60), -1)) == (10.5, 2440)
    assert (round(float(s1.max()), 1), round(float(fine[s1.argmax()] * 60))) == (10.6, 2407)
    assert round(float(om.speed[two.argmax()] * 60), -1) == 1250
    assert (round(float(two.max()), 2), round(float(s2.max()), 2)) == (0.65, 0.75)

    cracked = _run(_loaded(TRIALS[6]), 17.0)
    critical = min(w for w, r, _ in campbell(shaft_system(ShaftFault.CRACK), 3000.0 / RPM).criticals if r > 0)
    assert round(critical * RPM) == 1562 and cracked.system.crack.depth == 0.4
    sweep = cracked.sweeps[-1].sweep
    assert [round(sweep.peak(1, "y", k)[1] * RPM, -1) for k in (1, 2, 3)] == [1590, 810, 540]

    rub = _run(_loaded(TRIALS[7]), 60.0)
    t, _, v = rub.trend("x")
    assert rub.tripped and round(rub.t / 5) * 5 == 20 and round(abs(v[t > 3][0]) * 1e6) == 12
    assert -np.degrees(np.unwrap(np.angle(v[t > 3])))[-1] > 30.0  # against the spin
    from dataclasses import replace

    morton = _run(_loaded(replace(TRIALS[7], shaft=ShaftFault.MORTON, rpm=1450.0)), 60.0)
    assert morton.tripped and round(morton.t) == 37
    settles = _run(_loaded(replace(TRIALS[7], shaft=ShaftFault.MORTON, rpm=1100.0)), 30.0)
    _, _, v = settles.trend("x")
    assert not settles.tripped and round(abs(v[-1]) * 1e6) == 11  # the prediction's
