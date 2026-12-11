"""The Virtual modal test's view model (`view_models/modal_test.py`) on the live run: each panel, and what each
Thing to try says it shows (the node, the force noise, the short block, the exponential window, friction, two
accelerometers, one damper's complex modes), run to the end of its averages."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from vib_tutorial.core.identification import Method
from vib_tutorial.core.measurement import Estimator, Window
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.course.modal_test_trials import TRIALS
from vib_tutorial.view_models import modal_test as v
from vib_tutorial.view_models.live_modal_test import Exciter


def trial(name: str) -> v.ModalTestState:
    return next(t for t in TRIALS if t.name.startswith(name))


def run(state: v.ModalTestState):
    s = v.resolve(state, state.chain() or ChainSystem.uniform())
    live = v.live(s)
    while not live.done and live.t < 5000.0:
        live.advance(50.0)
    assert live.done
    return s, live


def zeta_error(view: v.ModesView, mode: int) -> float:
    """Mode `mode`'s (1-based) damping error, as the table prints it, in percent."""
    row = next(r for r in view.rows if r[0][0] == str(mode))
    text = row[6][0].replace("−", "-").replace(" %", "")
    return float(text)


def test_it_opens_on_the_hammer_with_every_accelerometer_and_the_force_window():
    s = v.resolve(v.ModalTestState("", ""), ChainSystem.uniform())
    assert (s.exciter, s.at, s.sensors, s.shown, s.window, s.block) == (
        Exciter.HAMMER,
        3,
        (),
        3,
        Window.FORCE_EXPONENTIAL,
        4096,
    )
    live = v.live(s)
    assert live.lines_across()[0] > v.LINES  # C-15: mode 1 has four lines or more at the opening block
    assert "<b>" not in v.lines_text(live)
    short = v.live(replace(s, block=1024))
    assert "<b>" in v.lines_text(short) and "Under 4 on mode 1" in v.info(short)


def test_the_panels_follow_the_run():
    s = v.resolve(v.ModalTestState("", "", block=256, averages=2), ChainSystem.uniform())
    live = v.live(s)
    assert v.frf_view(live, s).estimate.x.size == 0 and v.frf_view(live, s).exact.x.size > 0
    assert v.modes_view(live, s).rows == () and "once the averages are in" in v.modes_view(live, s).note
    live.advance(5.0)
    assert 0 < v.block_view(live, s).filled < 1 and "Block 1 of 2" in v.block_view(live, s).note
    hold = v.chain_view(live, hold=5.0)
    assert hold.force == pytest.approx(100.0, rel=0.05)  # the blow, held though it's over
    assert v.chain_view(live).force == 0.0
    while not live.done:
        live.advance(50.0)
    modes = v.modes_view(live, s)
    assert modes.count == 4 and modes.macs.shape == (4, 4) and modes.stabilization is not None
    assert v.frf_view(live, s, modes).fit.x.size > 0
    assert "All 2 blocks in" in v.readout(live)
    body = v.free_body(live)
    assert [a.name for a in body.arrows] == ["spring", "damper", "hammer"]  # m4: nothing above it


def test_a_force_at_a_node_misses_that_mode():
    s, live = run(trial("A force at a node"))
    modes = v.modes_view(live, s)
    assert modes.count == 3
    assert [r[2][0] for r in modes.rows if r[0][0] == "2"] == ["missed"]


def test_force_noise_reads_h1_low_and_h2_near():
    s, live = run(trial("Force noise"))
    e = live.estimate()
    assert e is not None
    truth = live.truth(e.freqs)
    peaks = [int(np.argmin(abs(e.freqs - m.fn_hz))) for m in live.result.modes]
    h1 = np.abs(e.H[peaks, -1]) / np.abs(truth[peaks, -1])
    live.set_processing(v.processing(replace(s, estimator=Estimator.H2)))
    e2 = live.estimate()
    assert e2 is not None
    h2 = np.abs(e2.H[peaks, -1]) / np.abs(truth[peaks, -1])
    assert h1.max() < 0.8 and (h2 > h1).all() and h2.mean() > 0.85


def test_response_noise_reads_h2_high_at_the_antiresonances():
    s, live = run(replace(trial("Force noise"), force_noise=0.0, response_noise=5.0, shown=0))
    live.set_processing(v.processing(replace(s, estimator=Estimator.H2)))
    e = live.estimate()
    assert e is not None
    truth = np.abs(live.truth(e.freqs)[:, 0])
    band = (e.freqs > 0.3) & (e.freqs < 7.0)
    lows = band & (truth < 0.3 * np.median(truth[band]))
    assert np.median(np.abs(e.H[lows, 0]) / truth[lows]) > 1.5


def test_a_short_block_reads_the_damping_high_from_the_peaks_but_lscf_reads_it():
    s, live = run(trial("A short block"))
    assert zeta_error(v.modes_view(live, s), 1) > 30
    assert abs(zeta_error(v.modes_view(live, replace(s, method=Method.LSCF)), 1)) < 1


def test_the_exponential_windows_damping_comes_off_when_asked():
    s, live = run(trial("The exponential window's damping"))
    assert zeta_error(v.modes_view(live, s), 1) > 150  # about three times too high
    assert abs(zeta_error(v.modes_view(live, replace(s, correct=True)), 1)) < 1


def test_burst_random_reads_every_mode():
    s, live = run(trial("Burst random"))
    assert all(abs(zeta_error(v.modes_view(live, s), k)) < 1 for k in (1, 2, 3, 4))


def test_friction_makes_a_harder_blow_read_taller_peaks():
    def peak(blow: float) -> float:
        _, live = run(replace(trial("Friction"), blow=blow))
        e = live.estimate()
        assert e is not None
        return float(np.abs(e.H[:, -1]).max())

    assert peak(200.0) > 1.6 * peak(20.0)


def test_two_accelerometers_cant_tell_four_shapes_apart():
    s, live = run(trial("Two accelerometers"))
    modes = v.modes_view(live, s)
    assert modes.count == 4 and live.sensors == (0, 1)
    off = modes.macs[~np.eye(4, dtype=bool)]
    assert off.max() > 0.8  # modes 1 and 2 look alike at m1 and m2
    _, every = run(replace(trial("Two accelerometers"), sensors=()))
    off_all = v.modes_view(every, s).macs[~np.eye(4, dtype=bool)]
    assert off_all.max() < 0.3


def test_one_damper_at_the_base_fits_complex_modes_but_not_real_ones():
    s, live = run(trial("One damper at the base"))
    fit = v.modes_view(live, s)
    assert fit.count == 4 and np.diag(fit.macs).min() > 0.99
    assert float(fit.rows[2][8][0]) < 0.3  # mode 3: MPC 0.2
    shape = v.shape_view(fit, s.shape)
    assert shape.found.x.size == 4 and shape.exact.x.size == 4 and "MPC 0.2" in shape.title
    assert np.abs(fit.shapes).max(axis=1) == pytest.approx(np.ones(4))  # largest entry 1
    real = v.modes_view(live, replace(s, real=True))
    assert np.diag(real.macs).min() < 0.75 and all(r[8][0] == "1" for r in real.rows)
    assert "real modes" in real.note and real.fit.shape[1] == 4
    while live.t < 1100.0:  # the ring long died away: its forces read 0, not 7×10⁻⁴⁴ nN
        live.advance(50.0)
    body = v.free_body(live)
    assert not any("×10" in a.label for a in (*body.arrows, body.net))
