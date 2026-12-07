"""The numbers `theory/signals.html` quotes and its page's trials' notes, worked out again (see
`tests/test_tutorial_numbers.py`, which checks every number in the notes is tied by a `quoted` call)."""

import math

import numpy as np
import pytest
from notes_quoting import quoted


def test_signals_trials():
    """Each trial's note on the live run (`view_models/live_signals.py`), as the page shows it; the notes' own
    numbers on `core/signals.py`."""
    import dataclasses
    import math

    from vib_tutorial.core.signals import Window, mass_loaded, nearest_line_reading, usable_band, window_props
    from vib_tutorial.course.signals_trials import TRIALS
    from vib_tutorial.view_models import signals as v

    def trial(name):
        return next(t for t in TRIALS if t.name == name)

    def ran(state, seconds):
        run = v.live(state)
        while run.t < seconds:
            run.advance(min(1.0, seconds - run.t + 1e-9))
        spec = run.spectrum()
        assert spec is not None
        return run, spec

    def line(spec, hz):
        return float(spec.amplitude[round(hz / spec.df)])

    # between lines, no window: 0.64 of the truth, and the leak 19 times the small tone
    between = trial("A tone between lines")
    run, spec = ran(between, 1.01)
    big, small = run.tone_truth()
    assert nearest_line_reading(spec, 50.5)[1] / big.acceleration == pytest.approx(0.64, abs=0.005)
    assert -window_props(Window.RECTANGULAR).scalloping_db == pytest.approx(3.9, abs=0.05)
    assert small.acceleration == pytest.approx(0.0012, abs=5e-5)
    assert line(spec, 70.0) / small.acceleration == pytest.approx(19, abs=0.5)
    # Hann, and flat top
    windows = trial("Windows")
    run, spec = ran(windows, 1.01)
    big, small = run.tone_truth()
    assert nearest_line_reading(spec, 50.5)[1] / big.acceleration == pytest.approx(0.85, abs=0.005)
    assert -window_props(Window.HANN).scalloping_db == pytest.approx(1.4, abs=0.05)
    assert line(spec, 70.0) / small.acceleration == pytest.approx(0.99, abs=0.005)
    run, spec = ran(dataclasses.replace(windows, window=Window.FLAT_TOP), 1.01)
    assert nearest_line_reading(spec, 50.5)[1] / big.acceleration == pytest.approx(0.999, abs=0.0005)
    assert window_props(Window.FLAT_TOP).main_lobe == 5
    # aliasing: 900 Hz at 124 Hz, 0.99 m/s²; filtered, 0.0015 of itself, −56 dB
    alias = trial("Aliasing")
    run, spec = ran(alias, 1.01)
    (tone,) = run.tone_truth()
    assert (1024 - 900, 1024 / 2, 1024 / 2.56) == (124, 512, 400)
    assert line(spec, 124.0) == pytest.approx(0.99, abs=0.005) and tone.acceleration == pytest.approx(0.99, abs=0.005)
    run, spec = ran(dataclasses.replace(alias, filtered=True), 1.01)
    assert line(spec, 124.0) / tone.acceleration == pytest.approx(0.0015, abs=5e-5)
    assert 20 * math.log10(line(spec, 124.0) / tone.acceleration) == pytest.approx(-56, abs=0.5)
    # a tone in noise: 0.054 m/s² against levels of 0.019 (4096) and 0.077 (256), 2.8 times
    noisy = trial("A tone in noise")
    run = v.live(noisy)
    (tone,) = run.tone_truth()
    assert tone.acceleration == pytest.approx(0.054, abs=5e-4) and noisy.force1 == 0.05 and noisy.noise == 0.5
    hann = window_props(Window.HANN)
    for block, level in ((4096, 0.019), (256, 0.077)):
        assert 2 * 0.5 * math.sqrt(hann.enbw / block) == pytest.approx(level, abs=0.0005)
    assert tone.acceleration / (2 * 0.5 * math.sqrt(hann.enbw / 4096)) == pytest.approx(2.8, abs=0.05)
    # noise, averaged: a single block's line scatters by 100 %; 64 averages, an eighth; the mode 1.2 Hz wide
    averaged = trial("Noise, averaged")
    assert 1 / math.sqrt(averaged.averages) == 1 / 8 and averaged.fs / averaged.block == 4
    assert 2 * v.zeta(averaged) * v.natural_hz(averaged) == pytest.approx(1.2, abs=0.05)
    assert v.natural_hz(averaged, loaded=False) == pytest.approx(30, abs=0.01)
    # a struck mode: 49.75 Hz, 1 Hz wide, four lines across it in a 4 s block; its peak on the truth
    struck = trial("A struck mode")
    assert v.natural_hz(struck, loaded=False) == pytest.approx(50, abs=0.005) and v.zeta(struck) == pytest.approx(
        0.01, abs=5e-5
    )
    assert v.natural_hz(struck) == pytest.approx(49.75, abs=0.005)
    assert 2 * v.zeta(struck) * v.natural_hz(struck) == pytest.approx(1, abs=0.01)
    assert struck.fs / struck.block == 0.25
    run, spec = ran(struck, 4.1)
    truth = v.spectrum_view(run, struck).truth.y
    assert float(np.max(spec.amplitude)) == pytest.approx(float(np.max(truth)), rel=0.03)
    # a chirp: blocks of 0.25 s, 75 % overlap, Δf Δt = 1
    chirp = trial("A chirp's spectrogram")
    assert chirp.block / chirp.fs == 0.25 and chirp.overlap == 75 and (chirp.fs / chirp.block) * 0.25 == 1
    # a heavy accelerometer: 49.75 Hz to 44.72 Hz, √(1/1.25) of 50 Hz
    heavy = trial("A heavy accelerometer")
    assert v.natural_hz(heavy) == pytest.approx(44.72, abs=0.005) == 50 * math.sqrt(1 / 1.25)
    assert usable_band(0.01) == pytest.approx(0.22, abs=0.005) and 0.218 * 30000 == pytest.approx(6.5e3, abs=60)

    # the notes' own numbers
    assert quoted("signals", "50 %") == 50
    assert usable_band(0.01) == pytest.approx(quoted("signals", "0.22"), abs=0.005)
    assert usable_band(0.7, accelerometer=False) == pytest.approx(quoted("signals", "1.7"), abs=0.05)
    assert usable_band(0.7, accelerometer=False) * quoted("signals", "4.5") == pytest.approx(
        7.6, abs=0.05
    )  # a geophone's
    assert usable_band(0.7) == pytest.approx(quoted("signals", "0.6"), abs=0.01)
    assert quoted("signals", "0.7") == 0.7  # ζ ≈ 0.7: the flat band
    assert usable_band(0.01, quoted("signals", "5 %") / 100) == usable_band(0.01)  # within 5 %
    assert 100 * (1 - mass_loaded(200.0, 0.5, 0.03) / 200) == pytest.approx(quoted("signals", "2.9 %"), abs=0.05)
    assert -window_props(Window.RECTANGULAR).scalloping_db == pytest.approx(quoted("signals", "3.9"), abs=0.05)
    # one block's line power of noise scatters by 100 %
    noise = np.abs(np.fft.rfft(np.random.default_rng(2).standard_normal(1 << 16))[1:-1]) ** 2
    assert 100 * noise.std() / noise.mean() == pytest.approx(quoted("signals", "100 %"), rel=0.03)


def test_signals_worked_example():
    """The page's opening state, started from rest (`view_models/signals.py`'s readouts), and the notes' other
    numbers."""
    import dataclasses

    from vib_tutorial.core.signals import FILTER_RATIO, Source, Window, window_props
    from vib_tutorial.view_models import signals as v
    from vib_tutorial.view_models.live_signals import blow_spectrum

    s = v.SignalsState("", "")
    m, ms = s.mass, s.sensor_mass
    assert (m, ms, s.damping, s.force1, s.force2) == (
        1.0,
        0.01,
        quoted("signals", "7.54"),
        1.0,
        quoted("signals", "0.1"),
    )
    assert s.stiffness == 35_000 + quoted("signals", "530.6")  # printed 35,530.6
    assert (s.f1, s.f2, s.fs, s.block, s.window, s.overlap, s.averages) == (50, 120, 1024, 1024, Window.HANN, 50, 1)
    # the body
    assert v.natural_hz(s, loaded=False) == pytest.approx(30, abs=5e-4)
    assert m + ms == quoted("signals", "1.01") and v.natural_hz(s) == pytest.approx(
        quoted("signals", "29.85"), abs=0.005
    )
    assert v.zeta(s) == pytest.approx(quoted("signals", "0.0199"), abs=5e-5) and round(v.zeta(s), 2) == quoted(
        "signals", "0.02"
    )
    # the truth: |A| at 50 and 120 Hz, near 1/(m + m_s) above the mode
    w50, w120 = 2 * math.pi * 50, 2 * math.pi * 120
    real, imag = s.stiffness - (m + ms) * w50**2, w50 * s.damping
    assert (round(w50**2), round(real), round(imag), round(math.hypot(real, imag))) == (98_696, -64_152, 2_369, 64_196)
    run = v.live(s)
    big, small = run.tone_truth()
    assert big.acceleration == pytest.approx(w50**2 / math.hypot(real, imag), rel=1e-5)
    assert big.acceleration == pytest.approx(quoted("signals", "1.537"), abs=5e-4)
    assert small.acceleration / small.force == pytest.approx(quoted("signals", "1.055"), abs=5e-4)
    assert small.acceleration == pytest.approx(quoted("signals", "0.1055"), abs=5e-5) and 1 / (m + ms) == pytest.approx(
        quoted("signals", "0.990"), abs=5e-4
    )
    # lines and the filter
    assert (s.block / s.fs, s.fs / s.block, s.fs / 2, s.fs / FILTER_RATIO) == (1.0, 1.0, 512.0, 400.0)
    assert FILTER_RATIO == quoted("signals", "2.56")
    source = Source()
    assert 2.56 * 120 / s.fs == pytest.approx(quoted("signals", "0.3"))
    assert 0.3**16 * 1e9 == pytest.approx(quoted("signals", "4.3"), abs=0.05)
    assert 2.56 * 624 / s.fs == pytest.approx(quoted("signals", "1.56"))
    gains = source.gain(np.array([120.0, 400.0, 624.0]), s.fs, True)
    assert gains[0] == pytest.approx(1, abs=1e-8) and gains[1] == pytest.approx(1 / math.sqrt(2))
    assert (1.56**16, gains[2], 20 * math.log10(gains[2])) == pytest.approx(
        (1230, quoted("signals", "0.0285"), -quoted("signals", "30.9")), rel=2e-3
    )
    # started from rest: the first block, and the steady ones after
    run.advance(1.01)  # the first block (0 to 1 s) shown
    first = run.spectrum()
    assert first is not None
    assert float(np.sum(first.psd) * first.df) == pytest.approx(quoted("signals", "1.206"), abs=5e-4)
    while run.t < 3.01:
        run.advance(0.5)
    spec = run.spectrum()
    assert spec is not None
    props = window_props(Window.HANN)
    assert (props.coherent_gain, props.coherent_gain * s.block, props.enbw) == (
        quoted("signals", "0.5"),
        512,
        quoted("signals", "1.5"),
    )
    assert spec.amplitude[[49, 50, 51, 119, 120, 121]] == pytest.approx(
        [
            quoted("signals", "0.769"),
            quoted("signals", "1.537"),
            quoted("signals", "0.769"),
            quoted("signals", "0.0528"),
            quoted("signals", "0.1055"),
            quoted("signals", "0.0528"),
        ],
        abs=5e-4,
    )
    view = v.spectrum_view(run, s)
    assert "reads 1.537 at 50 Hz (0.00 dB)" in view.note and "reads 0.1055 at 120 Hz (0.00 dB)" in view.note
    assert 20 * math.log10(spec.amplitude[50] / big.acceleration) == pytest.approx(quoted("signals", "0.00"), abs=0.005)
    mean_square = (big.acceleration**2 + small.acceleration**2) / 2
    assert float(np.sum(spec.psd) * spec.df) == pytest.approx(mean_square, rel=1e-3)
    assert mean_square == pytest.approx(quoted("signals", "1.187"), abs=5e-4)
    assert big.acceleration**2 / 2 == pytest.approx(quoted("signals", "1.18"), abs=0.005)
    assert spec.psd[50] == pytest.approx(big.acceleration**2 / 2 / 1.5, rel=1e-4)
    assert spec.psd[50] == pytest.approx(quoted("signals", "0.788"), abs=5e-4)
    assert (
        "its power 1.18 (m/s²)² spread over 1.5 lines"
        in v.spectrum_view(run, dataclasses.replace(s, scale=v.Scale.PSD)).note
    )
    # levels and bands
    rms50, rms120 = big.acceleration / math.sqrt(2), small.acceleration / math.sqrt(2)
    assert (rms50, rms120) == pytest.approx((quoted("signals", "1.087"), quoted("signals", "0.0746")), abs=5e-4)
    levels = 20 * np.log10(np.array([rms50, rms120]) / 1e-6)
    assert levels == pytest.approx([quoted("signals", "120.7"), quoted("signals", "97.5")], abs=0.05)
    third = 1000 * 10 ** np.array([-1.3, -0.9])
    edges = np.array([third * 10 ** -quoted("signals", "0.05"), third * 10 ** quoted("signals", "0.05")])
    assert edges.T.ravel() == pytest.approx(
        [quoted("signals", "44.7"), quoted("signals", "56.2"), quoted("signals", "112.2"), quoted("signals", "141.3")],
        abs=0.05,
    )
    # integrated
    a, b = big.acceleration, small.acceleration
    assert (1000 * a / w50, 1e6 * a / w50**2, 1000 * b / w120, 1e6 * b / w120**2) == pytest.approx(
        (quoted("signals", "4.89"), quoted("signals", "15.6"), quoted("signals", "0.140"), quoted("signals", "0.186")),
        rel=2e-3,
    )
    assert (a / b, (120 / 50) ** 2) == pytest.approx((quoted("signals", "14.6"), quoted("signals", "5.76")), abs=0.05)
    assert (a / w50**2) / (b / w120**2) == pytest.approx(84, abs=0.5)
    # mass loading
    assert 30 * math.sqrt(m / (m + ms)) == pytest.approx(quoted("signals", "29.85"), abs=0.005)
    assert 1 - math.sqrt(0.5 / 0.53) == pytest.approx(quoted("signals", "2.9 %") / 100, abs=5e-4)
    # the hammer: a half-sine of 100 N over 1 ms
    assert (s.hammer, s.tip) == (100, quoted("signals", "0.001"))
    blow = np.abs(blow_spectrum(s.hammer, s.tip, np.array([0.0, 333.0, 1500.0])))
    assert blow[0] == pytest.approx(2 * 100 * 0.001 / math.pi) and blow[0] == pytest.approx(
        quoted("signals", "0.064"), abs=5e-4
    )
    assert 1 - blow[1] / blow[0] == pytest.approx(quoted("signals", "10 %") / 100, abs=0.005)
    assert blow[2] / blow[0] < 1e-5 and quoted("signals", "1.5") / s.tip == 1500
    # the notes' other numbers: a drift, octave and third ratios
    drift = quoted("signals", "0.01")
    assert (drift * 10, 0.5 * drift * 10**2) == pytest.approx((quoted("signals", "0.1"), quoted("signals", "0.5")))
    assert (10**0.3, 10**0.1, 20 * math.log10(2)) == pytest.approx(
        (2.0, quoted("signals", "1.26"), quoted("signals", "6.02")), abs=0.005
    )
