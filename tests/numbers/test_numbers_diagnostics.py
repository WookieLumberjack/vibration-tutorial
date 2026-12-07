"""The numbers `theory/diagnostics.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_diagnostics_trials():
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
