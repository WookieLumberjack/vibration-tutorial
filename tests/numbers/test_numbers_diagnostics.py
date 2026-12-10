"""The numbers `theory/diagnostics.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call). The trials'
are the live machine's, loaded as the page loads them (`test_diagnostics_trials`)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_diagnostics_worked_example():
    """Machinery diagnostics: the healthy gearbox as the page runs it (paused at 6 s), the bearing's frequencies,
    the eccentric pinion's sidebands, severity, averaging and the run-up's crossing."""
    from vib_tutorial.core import diagnostics as dg
    from vib_tutorial.course.diagnostics_trials import TRIALS
    from vib_tutorial.view_models.live_machine import SIGNAL_S

    shaft = 1797 / 60
    c = dg.Casing()
    mesh = c.teeth * shaft
    assert (round(shaft, 2), c.teeth, round(mesh, 2)) == (
        quoted("diagnostics", "29.95"),
        27,
        quoted("diagnostics", "808.65"),
    )
    assert (round(2 * mesh, 1), round(3 * mesh, 2)) == (
        quoted("diagnostics", "1617.3"),
        quoted("diagnostics", "2425.95"),
    )
    assert (dg.FS, SIGNAL_S, dg.FS / dg.BLOCK) == (20480.0, 4.0, quoted("diagnostics", "2.5"))
    assert dg.MESH_HARMONICS == (1.0, quoted("diagnostics", "0.4"), quoted("diagnostics", "0.15"))  # the model's
    assert c.noise == quoted("diagnostics", "0.2") and c.zeta == quoted("diagnostics", "0.05")
    assert TRIALS[0].casing() == c and TRIALS[0].rpm == 1797.0  # the page's defaults
    healthy = _run(_loaded(TRIALS[0]), 6.0)
    sp = healthy.spectrum()
    read = [round(dg.line_amplitude(sp.freqs, sp.amplitude, f), 3) for f in (shaft, 2 * shaft)]
    read += [round(dg.line_amplitude(sp.freqs, sp.amplitude, h * mesh), 3) for h in (1, 2, 3)]
    assert read == [
        quoted("diagnostics", "0.450"),
        quoted("diagnostics", "0.180"),
        quoted("diagnostics", "0.999"),
        quoted("diagnostics", "0.399"),
        quoted("diagnostics", "0.152"),
    ]
    one, two = float(c.steady(1, shaft)), float(c.steady(2, shaft))
    assert (round(one, 4), round(two, 3)) == (quoted("diagnostics", "0.4495"), 0.18)
    push = c.unbalance * (2 * math.pi * shaft) ** 2
    assert (round(push, 3), round(one / push, 2), round(shaft / c.mode, 3)) == (
        quoted("diagnostics", "0.354"),
        quoted("diagnostics", "1.27"),
        quoted("diagnostics", "0.749"),
    )
    assert round(healthy.kurtosis(), 2) == quoted("diagnostics", "2.49")
    # The 6205's frequencies, from rolling without slip.
    b = c.bearing
    rb = b.ball / b.pitch
    assert (b.balls, b.contact_deg, round(rb, 4)) == (9, 0.0, quoted("diagnostics", "0.2034"))
    assert (b.ball * 1e3, b.pitch * 1e3) == pytest.approx(
        (quoted("diagnostics", "7.94"), quoted("diagnostics", "39.04"))
    )
    f = b.frequencies(shaft)
    assert (round(f["FTF"], 2), round(f["BPFO"], 1), round(f["BPFI"], 1), round(2 * f["BSF"], 1)) == (
        quoted("diagnostics", "11.93"),
        quoted("diagnostics", "107.4"),
        quoted("diagnostics", "162.2"),
        quoted("diagnostics", "141.2"),
    )
    assert (round(f["BPFO"] / shaft, 3), round(f["BPFI"] / shaft, 3)) == (
        quoted("diagnostics", "3.585"),
        quoted("diagnostics", "5.415"),
    )
    assert f["BPFO"] + f["BPFI"] == pytest.approx(b.balls * shaft)
    # An eccentric pinion: sidebands (s ± β)/2 beside the unit mesh line, and the page's reading of them.
    s, beta = c.gear_severity, 0.5 * c.gear_severity
    assert (s, beta) == (quoted("diagnostics", "0.3"), 0.15) and (
        round((s + beta) / 2, 3),
        round((s - beta) / 2, 3),
    ) == (quoted("diagnostics", "0.225"), quoted("diagnostics", "0.075"))
    ecc = _run(_loaded(TRIALS[1]), 6.0).spectrum()
    lines = [round(dg.line_amplitude(ecc.freqs, ecc.amplitude, mesh + k * shaft), 3) for k in (1, -1, 0)]
    assert lines == [quoted("diagnostics", "0.222"), quoted("diagnostics", "0.073"), quoted("diagnostics", "0.993")]
    # The envelope's band: the resonance's half-power band, and about 3ζ either side.
    assert (round(2 * c.zeta * c.resonance), round(3 * c.zeta * c.resonance)) == (300, 450)
    # Severity: each line's RMS velocity, the noise's over 10–1000 Hz, and the total.
    rms = [one / (2 * math.pi * shaft) / math.sqrt(2) * 1e3, two / (2 * math.pi * 2 * shaft) / math.sqrt(2) * 1e3]
    rms += [a / (2 * math.pi * h * mesh) / math.sqrt(2) * 1e3 for h, a in zip((1, 2, 3), c.mesh(shaft))]
    assert round(one / (2 * math.pi * shaft) * 1e3, 3) == quoted("diagnostics", "2.389")
    assert [round(v, 3) for v in rms] == [
        quoted("diagnostics", "1.689"),
        quoted("diagnostics", "0.338"),
        quoted("diagnostics", "0.139"),
        quoted("diagnostics", "0.028"),
        quoted("diagnostics", "0.007"),
    ]
    noise = math.sqrt(c.noise**2 / (dg.FS / 2) / (4 * math.pi**2) * (1 / 10 - 1 / 1000)) * 1e3
    assert round(noise, 3) == quoted("diagnostics", "0.099")
    total = math.sqrt(sum(v * v for v in rms) + noise**2)
    assert round(total, 2) == quoted("diagnostics", "1.73")
    assert quoted("diagnostics", "1.4") < total < quoted("diagnostics", "2.8")  # zone B (ISO 20816-3, rigid)
    assert round(0.25 * 2.8, 1) == quoted("diagnostics", "0.7")  # a significant change
    assert quoted("diagnostics", "4.5") > 2.8  # the C/D boundary
    t = np.linspace(0, 1, 100_000, endpoint=False)
    assert dg.kurtosis(np.sin(2 * math.pi * 50 * t)) == pytest.approx(
        quoted("diagnostics", "1.5"), abs=1e-3
    )  # a sine's
    # Time-synchronous averaging over the record's whole revolutions.
    revs = int(SIGNAL_S * shaft)
    assert (revs, round(math.sqrt(revs), 1), round(c.noise / math.sqrt(revs), 3)) == (
        119,
        quoted("diagnostics", "10.9"),
        quoted("diagnostics", "0.018"),
    )
    # The run-up: Q, the half-power band, and how many of the mode's cycles the 1X spends crossing it.
    assert (c.mode, c.mode_zeta, round(1 / (2 * c.mode_zeta), 1), round(2 * c.mode_zeta * c.mode, 1)) == (
        40.0,
        quoted("diagnostics", "0.03"),
        quoted("diagnostics", "16.7"),
        quoted("diagnostics", "2.4"),
    )
    run = TRIALS[5]
    assert (run.rpm, run.run_to, run.run_s) == (600.0, 4200.0, 20.0)
    for seconds, crossing, cycles in (
        (20.0, quoted("diagnostics", "0.8"), 32.0),
        (4.0, quoted("diagnostics", "0.16"), quoted("diagnostics", "6.4")),
    ):
        rate = (run.run_to - run.rpm) / 60 / seconds
        assert (round(2.4 / rate, 2), round(2.4 / rate * c.mode, 1)) == (crossing, cycles)
    assert (dg.PER_REV // 2, dg.REVS) == (32, 8)


def test_diagnostics_morton():
    """The Morton section: the loop's onset on the page's shaft, its gain below and past it, and how fast the bow
    grows and turns there."""
    from vib_tutorial.core.rotor_modes import morton_loop
    from vib_tutorial.core.rotor_simulator import RPM
    from vib_tutorial.view_models.live_machine import ShaftFault, shaft_system

    s = shaft_system(ShaftFault.MORTON)
    assert s.morton.time_constant == 10.0
    from vib_tutorial.course.diagnostics_trials import TRIP

    assert TRIP == quoted("diagnostics", "0.5") * 1e-3  # the protection's trip, on the shaft's whirl
    rpm = np.arange(1000.0, 1600.0, 1.0)
    onset = rpm[np.argmax(~morton_loop(s, rpm / RPM).stable)]
    assert onset == 1294
    below, past = (complex(morton_loop(s, [r / RPM]).gain[0]) for r in (1100.0, 1450.0))
    assert (round(below.real, 2), round(below.imag, 2)) == (
        quoted("diagnostics", "0.45"),
        -quoted("diagnostics", "0.34"),
    )
    assert (round(past.real, 2), round(past.imag, 2)) == (quoted("diagnostics", "1.82"), -quoted("diagnostics", "3.17"))
    rate = (past - 1) / s.morton.time_constant
    assert round(math.log(2) / rate.real, 1) == quoted("diagnostics", "8.5")
    assert round(2 * math.pi / -rate.imag) == 20 and rate.imag < 0  # a circle against the spin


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

    plain = min(w for w, r, _ in campbell(shaft_system(ShaftFault.RUB), 3000.0 / RPM).criticals if r > 0)
    assert round(plain * RPM) == 1584 and round(1300.0 / (plain * RPM), 2) == 0.82  # Newkirk's, below it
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
