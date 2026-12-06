"""Signals & spectra's live run (`view_models/live_signals.py`): the tones exact on a line, the live analyzer the
same as `core/signals.spectrum`, aliasing and the filter, the hammer, what a change as it runs keeps, the
accelerometer's own mass, and the triggered blocks."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from vib_tutorial.core.signals import Window, apparent, base_excited, mass_loaded, spectrum
from vib_tutorial.view_models.live_signals import (
    Acquisition,
    Body,
    Channel,
    Drive,
    Excitation,
    LiveSignals,
    Sensor,
    accelerance,
    accelerances,
    blow_spectrum,
    random_psd,
    steps_a_sample,
)

RAW = Acquisition(window=Window.RECTANGULAR, filtered=False)


def line(spec, hz: float) -> float:
    return float(spec.amplitude[round(hz / spec.df)])


def test_a_tone_on_a_line_reads_its_amplitude():
    """Settled, a tone on a line reads the body's acceleration times the sensor's own 1/(1 − r² + 2iζr)."""
    live = LiveSignals(acquisition=RAW)
    live.settle()
    live.advance(1.0)
    spec = live.spectrum()
    assert spec is not None and spec.blocks == 1
    for truth in live.tone_truth():
        r = truth.hz / live.sensor.hz
        sensor = base_excited(np.array([r]), live.sensor.zeta)[0][0]
        assert line(spec, truth.hz) == pytest.approx(truth.acceleration * sensor, rel=1e-6)


def test_the_force_channel_reads_the_force():
    live = LiveSignals(acquisition=dataclasses.replace(RAW, channel=Channel.FORCE))
    live.settle()
    live.advance(1.0)
    spec = live.spectrum()
    assert spec is not None
    assert line(spec, 50.0) == pytest.approx(1.0, rel=1e-9)
    assert line(spec, 120.0) == pytest.approx(0.1, rel=1e-9)


@pytest.mark.parametrize("window", list(Window))
def test_the_live_average_is_welchs_over_the_same_samples(window):
    """Blocks added as they fill, the last `averages` kept: `core/signals.spectrum` over those samples."""
    acq = Acquisition(block=256, window=window, overlap=0.5, averages=4, noise=0.1)
    live = LiveSignals(excitation=Excitation(drive=Drive.NOISE), acquisition=acq)
    live.advance(3.0)
    spec = live.spectrum()
    assert spec is not None and spec.blocks == 4
    _, y = live.samples.window(10.0)
    step = 128
    end = (live.blocks - 1) * step + 256
    ref = spectrum(y[end - (256 + 3 * step) : end, 0], acq.fs, 256, window, overlap=0.5)
    assert ref.blocks == 4
    np.testing.assert_allclose(spec.amplitude, ref.amplitude, rtol=1e-12)
    np.testing.assert_allclose(spec.psd, ref.psd, rtol=1e-12)


def test_a_tone_above_nyquist_folds_back_unless_filtered():
    tone = Excitation(f1=900.0, force1=1.0, force2=0.0)
    raw = LiveSignals(Body.tuned(30.0, 0.02), excitation=tone, acquisition=RAW)
    raw.settle()
    raw.advance(1.0)
    spec = raw.spectrum()
    assert spec is not None
    shown = apparent(900.0, 1024.0)
    assert shown == 124.0
    (truth,) = raw.tone_truth()
    assert line(spec, shown) == pytest.approx(truth.acceleration, rel=1e-3)
    filtered = LiveSignals(Body.tuned(30.0, 0.02), excitation=tone, acquisition=dataclasses.replace(RAW, filtered=True))
    filtered.settle()
    filtered.advance(1.0)
    spec = filtered.spectrum()
    assert spec is not None
    gain = 1.0 / math.sqrt(1.0 + (900.0 * 2.56 / 1024.0) ** 16)  # the 8-pole filter at 900 Hz
    assert line(spec, shown) == pytest.approx(truth.acceleration * gain, rel=1e-3)
    assert gain < 2e-3


def test_a_shorter_hammer_tip_spreads_its_force_wider():
    """The blow's force spectrum is flat to about 1/T and falls past it: a short tip excites more."""

    def force_spectrum(tip: float) -> np.ndarray:
        live = LiveSignals(
            excitation=Excitation(drive=Drive.NONE, tip=tip),
            acquisition=Acquisition(fs=8192.0, block=8192, window=Window.RECTANGULAR, channel=Channel.FORCE),
        )
        live.hit()
        live.advance(1.0)
        spec = live.spectrum()
        assert spec is not None
        return spec.amplitude

    hard, soft = force_spectrum(0.0005), force_spectrum(0.005)
    # each starts at its impulse, 2FT/π, over the block's second (the filter keeps the mean)
    for tip, amp in ((0.0005, hard), (0.005, soft)):
        assert amp[0] == pytest.approx(100.0 * 2 * tip / math.pi, rel=1e-3)
    assert hard[300] / hard[0] > 0.8  # flat past 300 Hz
    assert soft[300] / soft[0] < 0.05  # past its first null (1.5/T = 300 Hz)


def test_undamped_it_keeps_its_energy():
    live = LiveSignals(Body(damping=0.0), Sensor(zeta=0.0), Excitation(drive=Drive.NONE, tip=0.0005))
    live.hit()
    live.advance(0.01)
    e0 = live.energy()
    live.advance(1.0)
    assert live.energy() == pytest.approx(e0, rel=1e-6)


def test_a_new_mass_keeps_the_momentum_and_books_the_energy():
    live = LiveSignals(Body(damping=0.0), excitation=Excitation(drive=Drive.NONE))
    live.hit()
    live.advance(0.0123)
    y, v = live.x[0], live.x[1]
    p = live.body.mass * v
    before = live.energy()
    live.set_body(dataclasses.replace(live.body, mass=2.0))
    assert live.x[0] == y
    assert live.body.mass * live.x[1] == pytest.approx(p)
    assert live.jumps[-1].energy == pytest.approx(live.energy() - before)
    assert live.jumps[-1].energy < 0  # a heavier body moves slower: less kinetic energy
    live.set_body(dataclasses.replace(live.body, stiffness=2 * live.body.stiffness))
    assert live.x[0] == y  # a stiffer spring keeps the stretch
    assert live.jumps[-1].energy == pytest.approx(0.5 * live.body.stiffness / 2 * y * y, rel=1e-6)


def test_a_heavy_accelerometer_lowers_the_mode_it_measures():
    """The struck body's peak sits at √(m/(m + m_s)) of its own frequency: the sensor's mass loads it."""
    body = Body.tuned(30.0, 0.002)

    def peak(sensor_mass: float) -> float:
        live = LiveSignals(
            body,
            Sensor(mass=sensor_mass),
            Excitation(drive=Drive.NONE),
            Acquisition(fs=256.0, block=8192, window=Window.RECTANGULAR),
        )
        live.hit()
        while live.t < 32.5:
            live.advance(1.0)
        spec = live.spectrum()
        assert spec is not None
        return float(spec.freqs[np.argmax(spec.amplitude)])

    assert peak(0.001) == pytest.approx(30.0, abs=0.04)
    assert peak(0.25) == pytest.approx(mass_loaded(30.0, 1.0, 0.25), abs=0.04)


def test_auto_hits_start_each_block():
    acq = Acquisition(block=256, overlap=0.0, averages=8, window=Window.RECTANGULAR)
    live = LiveSignals(excitation=Excitation(drive=Drive.NONE, auto_hit=True), acquisition=acq)
    for _ in range(30):
        live.advance(0.037)
    starts = sorted(live.blows)
    assert np.allclose(np.diff(starts), 0.25)  # a block's length
    samples, _ = live.samples.window(100.0)
    assert np.isclose(samples, starts[0]).any()  # each blow starts on a block's first sample
    assert starts[0] == pytest.approx(1 / 1024)


def test_changing_the_averages_keeps_the_blocks_a_new_block_restarts():
    acq = Acquisition(block=128, averages=8)
    live = LiveSignals(excitation=Excitation(drive=Drive.NOISE), acquisition=acq)
    live.advance(1.0)
    assert live.spectrum().blocks == 8  # type: ignore[union-attr]
    live.set_acquisition(dataclasses.replace(acq, averages=4))
    assert live.spectrum().blocks == 4  # type: ignore[union-attr]
    live.set_acquisition(dataclasses.replace(acq, averages=4, block=256))
    assert live.spectrum() is None


def test_a_tone_change_joins_on_with_no_jump():
    live = LiveSignals()
    live.settle()
    live.advance(0.1)
    phases = live.x[-4:].copy()
    live.set_excitation(dataclasses.replace(live.excitation, f1=60.0, force1=2.0))
    np.testing.assert_array_equal(live.x[-4:], phases)
    live.advance(0.1)
    assert np.hypot(live.x[-4], live.x[-3]) == pytest.approx(1.0)


def test_the_step_lands_on_the_samples():
    for e, acq in ((Excitation(), Acquisition()), (Excitation(f1=2000.0), Acquisition(fs=512.0))):
        k = steps_a_sample(e, acq)
        live = LiveSignals(excitation=e, acquisition=acq)
        live.advance(0.5)
        t, _ = live.samples.window(1.0)
        np.testing.assert_allclose(np.diff(t), 1 / acq.fs)
        assert live.K == k


def test_accelerance_is_the_massed_bodys():
    body, sensor = Body.tuned(30.0, 0.02), Sensor(mass=0.0001, hz=1e6)
    w = 2 * math.pi * 30.0
    assert abs(accelerance(body, sensor, 30.0)) == pytest.approx(w * w / (body.damping * w), rel=1e-3)


def test_the_random_forces_rms_and_psd():
    live = LiveSignals(
        excitation=Excitation(drive=Drive.NOISE, random=2.0),
        acquisition=Acquisition(fs=4096.0, block=1024, channel=Channel.FORCE, filtered=False, averages=200),
    )
    while live.t < 40.0:
        live.advance(1.0)
    _, y = live.samples.window(100.0)
    assert float(np.sqrt(np.mean(y[:, 1] ** 2))) == pytest.approx(2.0, rel=0.02)
    spec = live.spectrum()
    assert spec is not None
    fs = 4096.0  # unfiltered, what lies above Nyquist folds back onto it: the samples' truth is the folded PSD
    truth = sum(random_psd(2.0, np.abs(spec.freqs + k * fs)) for k in range(-6, 7))
    band = (spec.freqs > 10) & (spec.freqs < 1500)
    assert np.mean(spec.psd[band] / truth[band]) == pytest.approx(1.0, rel=0.02)
    hz = np.linspace(0, 1e5, 400001)
    assert np.sum(random_psd(1.0, hz)) * (hz[1] - hz[0]) == pytest.approx(1.0, rel=1e-3)


def test_accelerances_and_the_blow():
    body, sensor = Body.tuned(30.0, 0.02), Sensor()
    hz = np.array([10.0, 30.0, 50.0])
    np.testing.assert_allclose(accelerances(body, sensor, hz), [accelerance(body, sensor, f) for f in hz])
    T = 0.002
    assert blow_spectrum(100.0, T, np.array([0.0]))[0] == pytest.approx(100.0 * 2 * T / math.pi)
    t = np.linspace(0, T, 20001)
    f = 250.0  # ωT = π: the formula's 0/0, worked out at a nudge
    direct = np.trapezoid(100.0 * np.sin(np.pi * t / T) * np.exp(-2j * np.pi * f * t), t)
    assert blow_spectrum(100.0, T, np.array([f]))[0] == pytest.approx(direct, abs=1e-6)


def test_each_block_joins_the_history():
    live = LiveSignals(acquisition=Acquisition(block=256, overlap=0.5))
    live.advance(1.0)
    assert len(live.history) == live.blocks == 7
    mids = [t for t, _ in live.history]
    assert np.allclose(np.diff(mids), 128 / 1024)
    assert mids[0] == pytest.approx((1 + 127.5) / 1024)  # the first sample at 1/f_s, the middle (N − 1)/2 on
