"""Operational modal analysis's methods on exact inputs: EFDD against a closed-form bell, the correlations SSI
starts from, the kurtosis that tells a sine from a mode, and the hammer test Model updating measures with. The live
record's spectra, FDD, EFDD and SSI on it are `tests/test_live_oma.py`'s and `tests/test_oma_view.py`'s."""

import numpy as np
import pytest

from vib_tutorial.core.identification import match_modes
from vib_tutorial.core.measurement import AA_CUTOFF
from vib_tutorial.core.modal import TWO_PI, modal_analysis
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.oma import Fdd, correlations, efdd, hammer_modes, harmonics, kurtosis

CHAIN = ChainSystem.uniform(4)
RESULT = modal_analysis(CHAIN)


def test_efdd_recovers_a_single_mode_from_its_bell():
    """A bell made exactly, |1/(ωₙ² − ω² + 2iζωₙω)|²: the autocorrelation's decay gives ζ, its crossings ωd."""
    fn, zeta = 2.0, 0.02
    freqs = np.linspace(0.0, 10.0, 20001)
    w, wn = TWO_PI * freqs, TWO_PI * fn
    s1 = 1.0 / np.abs(wn**2 - w**2 + 2j * zeta * wn * w) ** 2
    s = np.column_stack([s1, 1e-9 * np.ones_like(s1)])
    u = np.zeros((freqs.size, 2, 2), dtype=complex)
    u[:, 0, 0] = 1.0
    u[:, 1, 1] = 1.0
    mode = efdd(Fdd(freqs, s, u), int(np.argmax(s1)))
    assert mode.bell[1:].all()  # one mode everywhere: the whole band is its bell (but 0 Hz)
    assert mode.fn_hz == pytest.approx(fn, rel=1e-3) and mode.zeta == pytest.approx(zeta, rel=0.02)
    assert mode.extremes.size >= 10 and mode.crossings.size >= 10


def test_correlations_are_the_lagged_products():
    rng = np.random.default_rng(0)
    y = rng.standard_normal((500, 2))
    R = correlations(y, 3)
    z = y - y.mean(axis=0)
    assert R[2] == pytest.approx(z[2:].T @ z[:-2] / 498)
    assert R[0] == pytest.approx(R[0].T)


def test_a_low_kurtosis_is_a_harmonic_only_with_next_to_no_damping():
    """A mode with the sine in its band reads low too, but keeps its damping."""
    assert harmonics([0.05, 0.001, 0.003], [1.5, 1.5, 3.0]) == [False, True, False]


def test_kurtosis_of_a_sine_and_of_noise():
    rng = np.random.default_rng(1)
    t = np.arange(200_000) / 50.0
    shape = np.array([1.0, 0.5])
    sine = np.outer(np.sin(TWO_PI * 3.0 * t), shape)
    noise = rng.standard_normal((t.size, 2))
    assert kurtosis(sine, 50.0, shape, 3.0, 0.1) == pytest.approx(1.5, abs=0.02)
    assert kurtosis(noise, 50.0, shape, 3.0, 0.3) == pytest.approx(3.0, abs=0.1)


def test_the_hammer_test_model_updating_measures_with():
    modes, tau = hammer_modes(CHAIN, RESULT, 19.0, seed=1)
    rows = {r.mode: r for r in match_modes(modes, RESULT, AA_CUTOFF * 19.0 / 2) if r.mode}
    for k in (1, 2):
        r = rows[k]
        assert r.identified.fn_hz == pytest.approx(abs(r.exact) / TWO_PI, rel=0.005)
        assert r.identified.zeta == pytest.approx(-r.exact.real / abs(r.exact), rel=0.05)
    assert tau > 0


def test_welchs_sums_added_block_by_block_are_the_whole_records_and_scipys():
    """`WelchSums` (#574 item 8): a record added to as it grows gives the whole record's `cross_spectra`, and that is
    `scipy.signal.csd`'s (Hann, half overlap, each block's mean off)."""
    import scipy.signal

    from vib_tutorial.core.oma import WelchSums, cross_spectra

    y = np.random.default_rng(4).standard_normal((1000, 2))
    whole = cross_spectra(y, 50.0, 128)
    sums = WelchSums(128, 2)
    assert sums.spectra(50.0) is None
    for end in (100, 300, 301, 700, 1000):
        sums.add(y[:end])
    live = sums.spectra(50.0)
    assert live is not None and live.blocks == whole.blocks == 14
    assert live.G == pytest.approx(whole.G, rel=1e-12, abs=1e-15)
    _, g01 = scipy.signal.csd(y[:, 0], y[:, 1], 50.0, window="hann", nperseg=128, noverlap=64)
    assert np.conj(whole.G[:, 0, 1]) == pytest.approx(g01, rel=1e-9, abs=1e-12)
