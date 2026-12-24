"""Random vibration's live run (`view_models/live_random.py`): the chain shaken as it runs, its response's
estimates against the exact H G Hᴴ and Rice, and what a live change keeps and restarts."""

import math

import numpy as np
import pytest

from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.random_vibration import (
    LEVELS,
    Input,
    Output,
    Quantity,
    RandomInput,
    band_gain,
    gaussian_exceedance,
    peak_pdf,
    rms_scatter,
)
from vib_tutorial.view_models.live_random import EDGES, LiveRandom, shaped

CHAIN = ChainSystem(np.ones(4), np.full(4, 400.0), np.full(4, 2.0))
BASE = RandomInput(Input.BASE, 0.01, 0.5, 10.0)
FORCE = RandomInput(Input.FORCE_ONE, 1.0, 0.0, 10.0, mass=3)
LAST_ACCELERATION = Output(Quantity.ACCELERATION, 3)
BASE_SPRING = Output(Quantity.SPRING, 0)


def _run(live: LiveRandom, seconds: float) -> LiveRandom:
    for _ in range(round(seconds)):
        live.advance(1.0)
    return live


def test_the_band_has_butterworth_edges_and_the_knots_sinc4():
    inp = shaped(BASE)
    f = np.array([0.25, 0.5, 5.0, 10.0, 20.0])
    gain = band_gain(inp, f)
    assert gain[2] == pytest.approx(1.0, abs=1e-4)  # flat across the band
    assert gain[1] == pytest.approx(0.5, rel=1e-6) and gain[3] == pytest.approx(
        0.5, rel=1e-3
    )  # half power at each edge
    assert gain[0] == pytest.approx(1 / (1 + 2.0 ** (2 * EDGES)), rel=1e-3)  # an octave out: 48 dB down
    assert gain[4] == pytest.approx(1 / (1 + 2.0 ** (2 * EDGES)), rel=1e-3)
    knots = np.sinc(10.0 * inp.step) ** 4
    assert inp.psd(10.0) == pytest.approx(inp.si_level * gain[3] * knots)
    assert knots > 0.99
    with pytest.raises(ValueError, match="base"):
        shaped(RandomInput(Input.BASE, 0.01, 0.0, 10.0))  # a base shaken down to 0 Hz would wander off


def test_the_flat_band_is_as_it_was():
    flat = RandomInput(Input.BASE, 0.01, 0.0, 10.0)
    f = np.array([0.0, 5.0, 10.0, 10.5])
    assert flat.psd(f) == pytest.approx([flat.si_level, flat.si_level, flat.si_level, 0.0])
    assert flat.reach == (0.0, 10.0)


@pytest.mark.parametrize(
    ("inp", "out"),
    [
        (BASE, LAST_ACCELERATION),
        (FORCE, LAST_ACCELERATION),
        (RandomInput(Input.FORCE_ALL, 1.0, 0.0, 10.0), Output(Quantity.DISPLACEMENT, 3)),
        (BASE, BASE_SPRING),
    ],
)
def test_the_runs_rms_and_psd_are_the_exact_ones(inp, out):
    """The run's RMS within its scatter, 1/(2√(BT)), of H G Hᴴ's: the input it makes is the PSD `prediction`
    uses. Welch's estimate across the band, and at the peak (three lines, 7 across its half-power width), too."""
    live = LiveRandom(CHAIN, inp, out, seed=3)
    live.settle()
    _run(live, 5000)
    p = live.prediction
    assert live.statistics().rms == pytest.approx(p.rms, rel=3 * rms_scatter(p, 5000.0))  # three times its scatter
    spectrum = live.spectrum()
    assert spectrum is not None and spectrum.blocks >= 30
    exact = np.interp(spectrum.freqs, p.f, p.psd)
    band = (spectrum.freqs > 0.6) & (spectrum.freqs < 9.0)
    assert np.median(spectrum.psd[band] / exact[band]) == pytest.approx(1.0, abs=0.06)
    i = int(np.argmax(exact))
    assert spectrum.psd[i - 1 : i + 2].sum() == pytest.approx(exact[i - 1 : i + 2].sum(), rel=0.2)
    assert math.sqrt(np.trapezoid(spectrum.psd, spectrum.freqs)) == pytest.approx(p.rms, rel=0.05)


def test_miles_takes_the_input_at_each_modes_frequency():
    """On a band shaken flat through the modes, Miles' equation is as it was (within 1 % of the exact RMS); its
    input is the band's own at each mode."""
    live = LiveRandom(CHAIN, BASE)
    assert live.prediction.miles_rms == pytest.approx(live.prediction.rms, rel=0.01)
    for mode, fn, _zeta, _rms in live.prediction.miles:
        assert live.input.psd(fn) == pytest.approx(live.input.si_level, rel=0.01), mode


@pytest.mark.parametrize(("inp", "out"), [(BASE, BASE_SPRING), (FORCE, LAST_ACCELERATION)])
def test_the_runs_statistics_match_rice(inp, out):
    """A Gaussian response: its time beyond ±kσ, skewness and kurtosis, its histogram, its crossings and peaks,
    their heights (Rice's distribution) and each minute's largest value (Vanmarcke's, as the record's did)."""
    live = LiveRandom(CHAIN, inp, out, seed=5)
    live.settle()
    _run(live, 6000)
    st, r = live.statistics(), live.rice
    scale = r.sigma / st.rms  # the run's σ, not the exact: the shape is what's compared
    for k, frac in zip(LEVELS, st.exceedance, strict=True):  # beyond ±k exact σs: ±k·scale of its own
        assert frac == pytest.approx(gaussian_exceedance(k * scale), abs=0.008 * k), k
    assert abs(st.skewness) < 0.1 and st.kurtosis == pytest.approx(3.0, abs=0.2)
    centers = 0.5 * (st.bins[1:] + st.bins[:-1])
    gaussian = np.exp(-0.5 * (centers * scale) ** 2) / math.sqrt(2 * math.pi) * scale
    assert np.max(np.abs(st.density - gaussian)) < 0.03
    assert st.nu0 == pytest.approx(r.nu0, rel=0.03) and st.nu_peak == pytest.approx(r.nu_peak, rel=0.05)
    peak_centers = 0.5 * (st.peak_bins[1:] + st.peak_bins[:-1])
    assert np.max(np.abs(st.peak_density - peak_pdf(peak_centers * scale, r.alpha) * scale)) < 0.07
    assert st.maxima.size == 100
    # within 5 %, as the egui's (tests/live_random.rs): a hundred minutes' maxima scatter about that much
    assert np.mean(st.maxima) * scale == pytest.approx(r.clumped_peak_factor(60.0), rel=0.05)


def test_settled_it_counts_a_stationary_response():
    """Settling changes only where the run starts: the knots that follow are the same, so a settled run and one
    from rest differ by a free decay, gone after the settling time. From rest the response builds up over mode
    1's ~8 s; settled, it's there from the start (the first 10 s's mean square, over 16 runs)."""
    rest, settled = LiveRandom(CHAIN, BASE, seed=2), LiveRandom(CHAIN, BASE, seed=2)
    settled.settle()
    assert settled.t == 0.0 and settled.statistics().steps == 0 and settled.energy() > 0 and settled.x[2 * 4] == 0.0
    _run(rest, 60)
    _run(settled, 60)
    n = CHAIN.n
    relative = slice(0, 2 * n)  # the masses' motion (their place relative to the base drifts by a constant)
    gap = np.abs((settled.x - rest.x)[relative] - np.r_[np.full(n, settled.x[2 * n] - rest.x[2 * n]), np.zeros(n)])
    assert gap.max() < 1e-3 * np.abs(rest.x[relative]).max()
    ms = {"rest": [], "settled": []}
    for seed in range(16):
        for kind in ms:
            live = LiveRandom(CHAIN, BASE, seed=seed)
            if kind == "settled":
                live.settle()
            ms[kind].append(_run(live, 10).rms() ** 2 / live.prediction.rms**2)
    assert np.mean(ms["rest"]) < 0.75 < np.mean(ms["settled"])


def test_the_same_seed_runs_the_same():
    a, b = _run(LiveRandom(CHAIN, seed=9), 20), _run(LiveRandom(CHAIN, seed=9), 20)
    assert np.array_equal(a.trace.y[: a.trace.size], b.trace.y[: b.trace.size])
    c = _run(LiveRandom(CHAIN, seed=10), 20)
    assert not np.array_equal(a.trace.y[: a.trace.size], c.trace.y[: c.trace.size])


def test_a_heavier_mass_keeps_its_momentum_and_the_counting_restarts():
    live = _run(LiveRandom(CHAIN, BASE), 40)
    n = live.n
    v, x = live.x[n : 2 * n].copy(), live.x[:n].copy()
    before, rms, t = live.energy(), live.prediction.rms, live.t
    heavier = ChainSystem(np.array([1.0, 1.0, 1.0, 2.0]), CHAIN.stiffness, CHAIN.damping)
    live.set_system(heavier)
    assert live.x[2 * n - 1] == pytest.approx(v[-1] / 2)  # m v kept
    assert np.array_equal(live.x[: 2 * n - 1], np.concatenate([x, v[:-1]]))  # the rest as it was
    assert live.jumps[-1].energy == pytest.approx(live.energy() - before) and live.jumps[-1].energy < 0
    assert live.t == t and live.statistics().steps == 0 and live.blocks == 0  # the run carries on, counted anew
    assert live.prediction.rms != pytest.approx(rms, rel=1e-3)
    live.set_system(heavier)  # no change: nothing booked
    assert len(live.jumps) == 1


def test_a_springs_change_keeps_the_stretch_and_books_its_energy():
    live = _run(LiveRandom(CHAIN, BASE), 40)
    n, x = live.n, live.x.copy()
    stretch = x[0] - x[2 * n]  # spring 1, from the base to mass 1
    stiffer = ChainSystem(CHAIN.masses, np.array([800.0, 400.0, 400.0, 400.0]), CHAIN.damping)
    live.set_system(stiffer)
    assert np.array_equal(live.x, x)
    assert live.jumps[-1].energy == pytest.approx(0.5 * 400.0 * stretch**2)


def test_another_number_of_masses_is_another_chain():
    live = _run(LiveRandom(CHAIN, FORCE), 10)
    live.set_system(ChainSystem.uniform(3))
    assert live.t == 0.0 and live.n == 3 and not live.x.any()
    assert live.input.mass == 2 and live.output.index == 2  # what pointed past the chain's end, at its end now


def test_an_input_change_restarts_the_counting_not_the_run():
    live = _run(LiveRandom(CHAIN, BASE), 30)
    n, x = live.n, live.x.copy()
    live.set_input(RandomInput(Input.BASE, 0.02, 0.5, 8.0))  # the same filters, new corners: they carry on
    assert np.array_equal(live.x, x) and live.statistics().steps == 0 and live.t == pytest.approx(30.0)
    _run(live, 5)
    xg = live.x[2 * n]
    live.set_input(FORCE)  # a force: the base stops where it is
    assert live.x[2 * n] == xg and live.x[2 * n + 1] == 0.0
    _run(live, 5)
    assert live.x[2 * n] == xg


def test_an_output_or_block_change_restarts_only_what_it_counts():
    live = _run(LiveRandom(CHAIN, BASE, block=256), 60)
    assert live.blocks > 0 and live.statistics().steps > 0
    live.set_block(512)
    assert live.blocks == 0 and live.statistics().steps > 0  # the analyzer anew, the statistics kept
    live.set_stretch(10.0)
    assert live.statistics().maxima.size == 0 and live.statistics().steps > 0
    x = live.x.copy()
    live.set_output(BASE_SPRING)
    assert live.statistics().steps == 0 and np.array_equal(live.x, x)
    assert live.prediction.rms == pytest.approx(LiveRandom(CHAIN, BASE, BASE_SPRING).prediction.rms)


def test_the_running_rms_is_kept_every_half_second():
    live = _run(LiveRandom(CHAIN, BASE), 10)
    t = [p[0] for p in live.rms_history]
    assert t == pytest.approx(np.arange(1, 21) * 0.5)
    assert live.rms_history[-1][1] == pytest.approx(live.rms(), rel=0.05)
