"""The Virtual modal test's live run (`view_models/live_modal_test.py`): the estimate against the exact FRF, a blow's
spectrum, the double hit, the settling, burst random, friction, a live change and reprocessing."""

import numpy as np
import pytest

from vib_tutorial.core.measurement import Estimator, Processing, Window, settle_time
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.view_models.live_modal_test import Exciter, LiveModalTest, Measurement, sample_rate
from vib_tutorial.view_models.live_signals import blow_spectrum

RECT = Processing(window=Window.RECTANGULAR)
BAND = (0.3, 7.0)  # Hz: the default chain's four modes, 1.1 to 6.0 Hz


def _measure(live: LiveModalTest, chunk: float = 20.0, longest: float = 5000.0) -> None:
    while not live.done and live.t < longest:
        live.advance(chunk)


def _error(live: LiveModalTest) -> float:
    """The estimate's largest error in the band, as a share of each sensor's largest exact value."""
    e = live.estimate()
    assert e is not None
    truth = live.truth(e.freqs)
    band = (e.freqs > BAND[0]) & (e.freqs < BAND[1])
    return float((np.abs(e.H[band] - truth[band]) / np.abs(truth[band]).max(axis=0)).max())


def test_the_sample_rate_clears_the_highest_mode():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(averages=1))
    assert live.fs == sample_rate(live.result) == 20.0  # 1.25 × 5.98 Hz × 2.56 = 19.1, rounded up
    assert live.per == 8  # 8 steps across the 0.05 s blow at 20 samples a second
    assert live.lines_across()[0] == pytest.approx(2 * 0.0174 * 1.105 * 2048 / 20, rel=0.01)


def test_a_hammer_test_reads_the_exact_frf():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(at=1, sensors=(3, 0)), RECT)
    _measure(live)
    assert live.sensors == (0, 3) and len(live.blocks) == 5 and live.rejected == 0
    assert _error(live) < 0.01
    hits = len(live.hits)
    live.advance(500.0)
    assert len(live.hits) <= hits and len(live.blocks) == 5  # done: the hammer stops


def test_a_blow_is_a_half_sine():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(averages=1), RECT)
    _measure(live)
    e = live.estimate()
    assert e is not None
    band = (e.freqs > 0) & (e.freqs < 3.0)
    F = np.fft.rfft(e.f)[band] / live.fs
    exact = np.abs(blow_spectrum(100.0, 0.05, e.freqs[band]))
    assert np.abs(np.abs(F) - exact).max() < 0.02 * exact.max()


def test_a_second_blow_inside_a_block_rejects_it():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(auto=False, averages=3), RECT)
    live.hit()
    live.advance(20.0)
    live.hit()
    while live.t < 400.0:
        live.advance(10.0)
    assert live.rejected == 1 and len(live.blocks) == 1  # the block starts again from the second blow


def test_continuous_random_waits_for_the_chain_to_settle():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(exciter=Exciter.RANDOM, averages=40), Processing())
    wait = settle_time(live.result)
    live.advance(wait - 1.0)
    assert not live.blocks and live.filled() == 0.0
    _measure(live, 50.0)
    e = live.estimate()
    assert e is not None
    truth = live.truth(e.freqs)
    modes = np.array([m.fn_hz for m in live.result.modes])
    far = (np.abs(e.freqs[:, None] - modes).min(axis=1) > 0.3) & (e.freqs > BAND[0]) & (e.freqs < BAND[1])
    assert np.abs(e.H[far] - truth[far]).max() < 0.06 * np.abs(truth[far]).max()
    assert np.nanmin(e.coherence[far]) > 0.95


def test_burst_random_needs_no_window():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(exciter=Exciter.BURST), RECT)
    _measure(live)
    assert _error(live) < 0.01


def test_friction_makes_the_frf_depend_on_the_blow():
    def peak(friction: float, blow: float) -> float:
        live = LiveModalTest(ChainSystem.uniform(friction=friction), Measurement(blow=blow, averages=2), RECT)
        _measure(live)
        e = live.estimate()
        assert e is not None
        return float(np.abs(e.H[:, -1]).max())

    assert peak(0.0, 20.0) == pytest.approx(peak(0.0, 200.0), rel=1e-9)  # linear: the same at any level
    assert peak(0.5, 20.0) < 0.6 * peak(0.5, 200.0)  # friction holds a light blow's ring back


def test_a_live_change_keeps_momentum_and_measures_again():
    chain = ChainSystem.uniform()
    live = LiveModalTest(chain, Measurement(averages=3), RECT)
    live.advance(150.0)
    n = live.n
    before = chain.masses * live.z[n:]
    heavier = ChainSystem(np.array([1.0, 1.0, 2.0, 1.0]), chain.stiffness, chain.damping)
    live.set_system(heavier)
    assert np.allclose(heavier.masses * live.z[n:], before)
    assert live.blocks == [] and live.edits == [pytest.approx(150.0)]
    _measure(live)
    assert _error(live) < 0.01  # the new chain's FRF


def test_a_new_test_measures_again_and_processing_doesnt():
    live = LiveModalTest(ChainSystem.uniform(), Measurement(averages=3), RECT)
    _measure(live)
    e = live.estimate()
    assert e is not None
    noisy = Processing(window=Window.RECTANGULAR, force_noise=0.05)
    live.set_processing(noisy)
    h1 = live.estimate()
    assert h1 is not None and h1.count == 3 and not np.allclose(h1.H, e.H)
    live.set_processing(Processing(window=Window.RECTANGULAR, force_noise=0.05, estimator=Estimator.H2))
    h2 = live.estimate()
    assert h2 is not None
    band = (e.freqs > BAND[0]) & (e.freqs < BAND[1])
    assert np.mean(np.abs(h2.H[band])) > np.mean(np.abs(h1.H[band]))  # force noise biases H1 low
    live.set_measurement(Measurement(averages=3, sensors=(2,)))
    assert live.blocks == [] and live.estimate() is None and live.sensors == (2,)
