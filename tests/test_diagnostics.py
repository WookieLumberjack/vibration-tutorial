import math

import numpy as np
import pytest

from vib_tutorial.core.diagnostics import (
    Bearing,
    Casing,
    RunRecord,
    amplitude_spectrum,
    cepstrum,
    envelope_spectrum,
    line_amplitude,
    mode_filter,
    order_map,
    order_track,
    ring_filter,
)


def test_6205_defect_frequencies():
    f = Bearing().frequencies(1.0)  # per unit shaft speed
    assert (f["FTF"], f["BPFO"], f["BPFI"], f["BSF"]) == pytest.approx((0.3983, 3.5848, 5.4152, 2.3568), abs=1e-4)
    assert f["BPFO"] + f["BPFI"] == pytest.approx(Bearing().balls)


def test_ring_filter_is_the_sampled_impulse_response():
    fs, fn, zeta = 20480.0, 3000.0, 0.05
    b, a = ring_filter(fn, zeta, fs)
    x = np.zeros(400)
    x[0] = 1.0
    import scipy.signal

    y = scipy.signal.lfilter(b, a, x)
    t = np.arange(400) / fs
    wn = 2 * math.pi * fn
    wd = wn * math.sqrt(1 - zeta**2)
    exact = np.exp(-zeta * wn * t) * np.sin(wd * t)
    scale = y[1] / exact[1]
    assert y[1:] == pytest.approx(scale * exact[1:], abs=1e-12)
    fine = np.linspace(0, 1e-3, 20001)
    assert scale * np.max(np.exp(-zeta * wn * fine) * np.sin(wd * fine)) == pytest.approx(1.0, rel=1e-6)


def test_mode_filter_reaches_the_steady_state():
    import scipy.signal

    c = Casing(mode=40.0, mode_zeta=0.03)
    fs = 2048.0
    b, a = mode_filter(c.mode, c.mode_zeta, fs)
    wn = 2 * math.pi * c.mode
    for f in (15.0, 39.0, 90.0):
        t = np.arange(int(20 * fs)) / fs
        y = scipy.signal.lfilter(b, a, np.cos(2 * math.pi * f * t))
        tail = y[-int(2 * fs) :]
        w = 2 * math.pi * f
        steady = w * w / abs(wn * wn - w * w + 2j * c.mode_zeta * wn * w)  # acceleration per unit force/mass
        assert np.max(np.abs(tail)) == pytest.approx(steady, rel=2e-3)


def test_an_order_stays_on_its_line_through_a_run_up():
    fs, seconds, start, end = 2048.0, 10.0, 5.0, 60.0
    t = np.arange(int(seconds * fs) + 1) / fs
    theta = 2 * math.pi * (start * t + (end - start) * t * t / (2 * seconds))
    speed = start + (end - start) * t / seconds
    rec = RunRecord(t, 0.7 * np.cos(3 * theta + 0.4), theta, speed, fs)
    om = order_map(rec)
    assert order_track(om, 3) == pytest.approx(0.7, rel=1e-3)
    assert np.max(order_track(om, 2)) < 1e-3
    assert om.axis[-1] == 32.0  # past the mesh at order 27


def test_flat_top_reads_a_tone_between_lines():
    fs = 20480.0
    t = np.arange(81920) / fs
    s = amplitude_spectrum(0.8 * np.sin(2 * math.pi * 1001.3 * t), fs)
    assert line_amplitude(s.freqs, s.amplitude, 1001.3) == pytest.approx(0.8, rel=0.01)


def test_envelope_of_a_modulated_carrier():
    fs = 20480.0
    t = np.arange(81920) / fs
    x = (1 + 0.3 * np.cos(2 * math.pi * 37.0 * t)) * np.cos(2 * math.pi * 3000.0 * t)
    s = envelope_spectrum(x, fs, (2500.0, 3500.0))
    assert line_amplitude(s.freqs, s.amplitude, 37.0) == pytest.approx(0.3, rel=0.02)


def test_cepstrum_finds_a_comb_spacing():
    fs = 20480.0
    t = np.arange(81920) / fs
    x = sum(np.cos(2 * math.pi * (500 + 25 * k) * t) for k in range(-8, 9))
    x = x + 0.01 * np.random.default_rng(1).standard_normal(t.size)
    q, c = cepstrum(x, fs)
    keep = q > 0.002
    assert q[keep][np.argmax(c[keep])] == pytest.approx(1 / 25, abs=2 / fs)
