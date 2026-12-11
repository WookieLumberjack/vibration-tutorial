"""Operational modal analysis's live run (`view_models/live_oma.py`): the ambient forces stepped exactly, the live
Welch against `core/oma.cross_spectra` and the exact H G Hᴴ, FDD and EFDD on the record, a force at a node, a
machine's sine, the record's start, and the live changes."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core import oma
from vib_tutorial.core.measurement import settle_time
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.oma import Colour
from vib_tutorial.view_models.live_oma import Ambient, LiveOma, OmaProcessing

QUIET = OmaProcessing(block=1024, noise=0.0)


def run(ambient: Ambient, processing: OmaProcessing = QUIET, system: ChainSystem | None = None) -> LiveOma:
    live = LiveOma(system or ChainSystem.uniform(), ambient, processing)
    while not live.done:
        live.advance(200.0)
    return live


def peaks(live: LiveOma, most: int = 4) -> list[float]:
    spectra = live.spectra()
    assert spectra is not None
    f = oma.fdd(spectra)
    return [float(f.freqs[k]) for k in oma.pick_peaks(f, (0.5, live.fs / 2.56), most)]


def test_it_opens_at_rest_and_records_once_the_chain_has_settled():
    live = LiveOma(ChainSystem.uniform())
    assert live.fs == 20.0 and live.t == 0 and not live.z.any() and live.spectra() is None
    assert live.lines_across()[0] > 4  # the Virtual modal test's rule, at the default block
    assert live.settling == pytest.approx(settle_time(live.result), abs=2 / live.fs)  # from the next sample
    live.advance(settle_time(live.result) - 1.0)
    assert live.y.shape[0] == 0 and live.settling > 0
    live.advance(2.0)
    assert 0 < live.y.shape[0] <= round(1.0 * live.fs) + 1 and live.settling == 0
    assert live.forces.any() and live.accel.any()  # forced, at every mass


@pytest.mark.parametrize("colour", [Colour.WHITE, Colour.LOW_PASS])
def test_the_live_spectra_are_welchs_and_match_the_exact_ones(colour):
    live = run(Ambient(duration=2000.0, colour=colour, corner_hz=1.6))
    spectra = live.spectra()
    assert spectra is not None and spectra.blocks == live.blocks_wanted()
    reference = oma.cross_spectra(live.measured(), live.fs, QUIET.block)
    assert spectra.G == pytest.approx(reference.G, rel=1e-9, abs=1e-12 * np.abs(reference.G).max())
    exact = live.truth(spectra.freqs)
    band = (spectra.freqs > 0.3) & (spectra.freqs < 6.5)
    measured = np.trace(spectra.G, axis1=1, axis2=2).real[band]
    truth = np.trace(exact, axis1=1, axis2=2).real[band]
    assert measured.sum() / truth.sum() == pytest.approx(1.0, abs=0.08)
    assert np.median(measured / truth) == pytest.approx(1.0, abs=0.08)


def test_fdd_and_efdd_find_the_light_modes():
    live = run(Ambient(), OmaProcessing())  # the hour's record, 4096 blocks
    spectra = live.spectra()
    assert spectra is not None
    f = oma.fdd(spectra)
    modes = oma.identify(f, oma.pick_peaks(f, (0.5, live.fs / 2.56), 4))
    for exact in live.result.modes[:2]:
        found = min(modes, key=lambda m: abs(m.fn_hz - exact.fn_hz))
        assert found.fn_hz == pytest.approx(exact.fn_hz, rel=0.01)
        assert found.zeta == pytest.approx(exact.zeta_modal, rel=0.1)


def test_forces_at_a_node_leave_that_mode_out():
    live = run(Ambient(at=2, duration=2000.0), OmaProcessing(block=2048))
    mode2 = live.result.modes[1].fn_hz
    assert all(abs(f - mode2) > 0.05 * mode2 for f in peaks(live))  # m3 is mode 2's node
    assert any(abs(f - live.result.modes[0].fn_hz) < 0.02 for f in peaks(live))


def test_a_machines_sine_is_a_sharp_peak_with_a_sines_kurtosis():
    live = run(Ambient(duration=2000.0, machine_hz=2.144), OmaProcessing(block=2048))
    spectra = live.spectra()
    assert spectra is not None
    f = oma.fdd(spectra)
    modes = oma.identify(f, oma.pick_peaks(f, (0.5, live.fs / 2.56), 5))
    kurt = oma.harmonic_flags(live.measured(), live.fs, f, modes)
    sine = min(range(len(modes)), key=lambda k: abs(modes[k].peak_hz - 2.144))
    assert abs(modes[sine].peak_hz - 2.144) < 0.02 and modes[sine].zeta < 0.01
    assert kurt[sine] < 2.0 and all(k > 2.5 for i, k in enumerate(kurt) if i != sine)
    assert oma.harmonics([m.zeta for m in modes], kurt) == [i == sine for i in range(len(modes))]


def test_a_live_change_records_again_and_processing_only_reprocesses():
    live = LiveOma(ChainSystem.uniform(), Ambient(duration=600.0), QUIET)
    live.advance(200.0)
    held = live.y.shape[0]
    assert held > 0
    before = live.spectra()
    assert before is not None
    live.set_processing(OmaProcessing(block=1024, noise=0.5))  # reprocessed: the same samples, noisier
    noisy = live.spectra()
    assert noisy is not None and live.y.shape[0] == held and not np.allclose(noisy.G, before.G)
    live.set_ambient(Ambient(duration=900.0))  # a longer record goes on
    assert live.y.shape[0] == held and not live.edits
    live.set_ambient(Ambient(duration=900.0, sensors=(0, 3)))
    assert live.y.shape == (0, 2) and len(live.edits) == 1
    live.advance(1.0)  # (changes closer than `MARK_GAP` share a mark)
    momentum = float(live.system.masses @ live.z[4:8])
    heavier = ChainSystem(np.array([1.0, 2.0, 1.0, 1.0]), np.full(4, 400.0), np.full(4, 2.0))
    live.set_system(heavier)
    assert float(heavier.masses @ live.z[4:8]) == pytest.approx(momentum)  # a capture keeps momentum
    assert live.y.shape[0] == 0 and len(live.edits) == 2 and live.settling <= 1 / live.fs  # no wait: the change is seen
    live.advance(10.0)
    assert live.y.shape[0] > 0
    live.set_system(ChainSystem.uniform(3))
    assert live.n == 3 and live.t == 0 and live.sensors == (0,)


def test_a_low_passed_force_starves_the_higher_modes():
    white = run(Ambient(duration=1000.0))
    low = run(Ambient(duration=1000.0, colour=Colour.LOW_PASS, corner_hz=1.6))
    top = white.result.modes[3].fn_hz

    def at(live: LiveOma, f: float) -> float:
        spectra = live.spectra()
        assert spectra is not None
        return float(np.trace(spectra.G[int(np.argmin(abs(spectra.freqs - f)))]).real)

    assert at(low, top) / at(white, top) < 0.05
    assert at(low, 1.105) / at(white, 1.105) > 0.5
