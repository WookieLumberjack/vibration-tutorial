"""Operational modal analysis's view model (`view_models/oma.py`): the panels on the live run, and every trial's
claim checked on the record it makes (the page's first, `SEED`)."""

from __future__ import annotations

from functools import cache

import pytest
from notes_quoting import quoted

from vib_tutorial.core.model import ChainSystem
from vib_tutorial.course.oma_trials import TRIALS
from vib_tutorial.view_models import oma as v


def trial(name: str) -> v.OmaState:
    return next(t for t in TRIALS if t.name.startswith(name))


@cache
def recorded(name: str | None):
    """A trial's record (None: the opening), in full, with EFDD and SSI on it, on the uniform chain."""
    t = trial(name) if name else v.OmaState("", "")
    s = v.resolve(t, t.chain() or ChainSystem.uniform())
    run = v.live(s)
    while not run.done:
        run.advance(400.0)
    return run, v.analyze(run), v.ssi_fit(run)


def matched(run, modes) -> dict[int, object]:
    from vib_tutorial.core.identification import match_modes

    hi = v.band(run)[1]
    return {r.mode: r.identified for r in match_modes(modes, run.result, hi, run.sensors) if r.mode and r.identified}


def exact_zeta(run, mode: int) -> float:
    return run.result.modes[mode - 1].zeta_modal


def test_the_opening_finds_every_mode_and_the_panels_are_drawn():
    run, a, ssi = recorded(None)
    assert run.fs == 20.0 and a.blocks == 34
    efdd, by_ssi = matched(run, a.found()), matched(run, ssi.found())
    assert sorted(efdd) == sorted(by_ssi) == [1, 2, 3, 4]
    assert efdd[1].zeta == pytest.approx(exact_zeta(run, 1), rel=0.1)
    sv = v.spectrum_view(run, a)
    assert len(sv.bells) == len(sv.peaks) == 4 and not sv.harmonics and "34 of 34 blocks" in sv.note
    mv = v.modes_view(run, a, ssi)
    assert len(mv.rows) == 4 and all(len(r) == len(v.HEADERS) for r in mv.rows) and mv.count == 4
    assert mv.rows[0][3][0] == "1.107" and mv.rows[0][5][0] == "1.105"
    ev = v.efdd_view(a, 1)
    assert ev.envelope.x.size and "ζ = 1.64 %" in ev.note and "a bell of 413 lines" in ev.note
    # the notes' worked example, on this record
    assert (efdd[1].fn_hz, 100 * efdd[1].zeta) == pytest.approx(
        (quoted("oma", "1.107"), quoted("oma", "1.64 %")), abs=5e-3
    )
    assert 100 * (1 - efdd[1].zeta / exact_zeta(run, 1)) == pytest.approx(quoted("oma", "5.4 %"), abs=0.05)
    assert 100 * efdd[4].zeta == pytest.approx(quoted("oma", "4.27 %"), abs=5e-3)
    assert efdd[4].zeta < exact_zeta(run, 4) / 2
    shown = [quoted("oma", "1.105"), quoted("oma", "3.189"), quoted("oma", "4.869"), quoted("oma", "6.06")]
    assert [by_ssi[k].fn_hz for k in (1, 2, 3, 4)] == pytest.approx(shown, abs=5e-3)
    shown = [quoted("oma", "1.66"), quoted("oma", "4.74"), quoted("oma", "7.74"), quoted("oma", "9.35 %")]
    assert [100 * by_ssi[k].zeta for k in (1, 2, 3, 4)] == pytest.approx(shown, abs=5e-3)
    assert 100 * (1 - by_ssi[4].zeta / exact_zeta(run, 4)) == pytest.approx(quoted("oma", "0.5 %"), abs=0.05)
    assert quoted("oma", "2.9") <= min(a.kurt) and max(a.kurt) <= quoted("oma", "3.2")
    sview = v.ssi_view(run, a, ssi)
    assert sview.diagram is not None and len(sview.diagram.used.x) == len(ssi.poles) == 4
    assert v.readout(run).startswith("The record is in")


def test_a_peak_inside_a_bell_is_the_same_mode_and_ssis_columns_run_up_the_orders():
    from vib_tutorial.core.oma import identify

    run, a, ssi = recorded(None)
    assert a.fdd is not None
    line = a.modes[0].line
    (mode,) = identify(a.fdd, [line, line + 2, line - 3])
    assert mode.line == line
    rows, order = v.ssi_settings(run)
    assert (rows, order) == (36, 60) and len(ssi.stab.orders) == 30
    assert max(max(r, default=0) for r in ssi.stab.runs) >= 20  # mode 1's stable column


def test_the_free_body_sums_to_m_a_and_the_strip_shows_each_sensor():
    run = v.live(v.resolve(v.OmaState("", "", machine_hz=2.0), ChainSystem.uniform()))
    run.advance(80.0)
    for i in (0, 2):
        body = v.free_body(run, i)
        assert body.net.value == pytest.approx(run.system.masses[i] * run.accel[i], rel=1e-6, abs=1e-9)
        names = [a.name for a in body.arrows]
        assert "ambient" in names and ("machine" in names) == (i == 0)
    strip = v.strip(run)
    assert len(strip.signals) == 4 and strip.top > 0 and strip.record_from is None
    assert v.chain_view(run, 2).target == 2


def test_before_the_first_block_the_panels_wait():
    run = v.live(v.resolve(v.OmaState("", ""), ChainSystem.uniform()))
    run.advance(5.0)
    a = v.analyze(run)
    assert a.fdd is None and "settling" in v.spectrum_view(run, a).note and "settling" in v.readout(run)
    assert v.ssi_fit(run) is None and "Fit now" in v.ssi_view(run, a, None).note
    assert v.efdd_view(a, 1).note == "No peak found yet."


def test_a_short_record_scatters_the_damping():
    run, a, _ = recorded("A short record")
    assert a.blocks == 4
    assert 0.4 < matched(run, a.found())[1].zeta / exact_zeta(run, 1) < 0.65  # "about half"


def test_short_blocks_raise_the_damping():
    run, a, _ = recorded("Short blocks")
    assert 1.6 < matched(run, a.found())[1].zeta / exact_zeta(run, 1) < 2.1  # "nearly twice"


def test_forces_at_a_node_lose_mode_2():
    run, a, ssi = recorded("Forces at m3")
    assert 2 not in matched(run, a.found()) and 2 not in matched(run, ssi.found())
    assert 1 in matched(run, a.found())


def test_colored_forces_lose_mode_4_to_efdd_not_ssi():
    run, a, ssi = recorded("Colored forces")
    efdd = matched(run, a.found())
    assert 4 not in efdd and sorted(matched(run, ssi.found())) == [1, 2, 3, 4]
    extras = [m for m in a.found() if all(abs(m.fn_hz - x.fn_hz) > 1e-9 for x in efdd.values())]
    assert extras and all(m.zeta < 0.001 for m in extras)


def test_noisy_sensors_drown_the_damped_modes_bells():
    run, a, ssi = recorded("Noisy sensors")
    efdd, by_ssi = matched(run, a.found()), matched(run, ssi.found())
    for mode in (3, 4):
        assert efdd[mode].zeta / exact_zeta(run, mode) < 0.02  # "a hundred times too low"
        assert by_ssi[mode].zeta == pytest.approx(exact_zeta(run, mode), rel=0.1)  # "holds"


def test_ssi_gets_the_close_damped_modes_efdd_cuts_short():
    run, a, ssi = recorded("SSI on close")
    assert matched(run, a.found())[4].zeta / exact_zeta(run, 4) < 0.5
    assert matched(run, ssi.found())[4].zeta == pytest.approx(exact_zeta(run, 4), rel=0.05)


def test_a_machine_is_crossed_out_by_its_kurtosis():
    run, a, _ = recorded("A machine running")
    assert run.ambient.machine_hz == pytest.approx(2.144)
    flagged = [m for m, h in zip(a.modes, a.harmonic, strict=True) if h]
    kurt = [k for k, h in zip(a.kurt, a.harmonic, strict=True) if h]
    assert len(flagged) == 1 and abs(flagged[0].peak_hz - 2.144) < 0.01 and kurt[0] < 2.0
    assert kurt[0] == pytest.approx(quoted("oma", "1.68"), abs=5e-3)
    modes = [k for k, h in zip(a.kurt, a.harmonic, strict=True) if not h]
    assert quoted("oma", "2.9") <= min(modes) and max(modes) <= quoted("oma", "3.2")
    assert sorted(matched(run, a.found()))[:2] == [1, 2]
    assert v.spectrum_view(run, a).harmonics and "harmonic" in v.modes_view(run, a, None).rows[-1][0][0]


def test_a_machine_near_a_mode_hides_it_from_fdd_not_ssi():
    run, a, ssi = recorded("A machine near a mode")
    assert run.ambient.machine_hz == pytest.approx(3.247)
    (sine,) = [k for m, k, h in zip(a.modes, a.kurt, a.harmonic, strict=True) if h and abs(m.peak_hz - 3.247) < 0.01]
    assert sine == pytest.approx(quoted("oma", "1.58"), abs=5e-3)
    assert 2 not in matched(run, a.found()) and 2 in matched(run, ssi.found())
