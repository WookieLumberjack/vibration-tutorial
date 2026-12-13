"""The Fatigue page's live bracket (`view_models/live_fatigue.py`) and the streaming rainflow under it."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from vib_tutorial.core.fatigue import Curve, Rainflow, Stress, rainflow, synthesize
from vib_tutorial.view_models.live_fatigue import Bracket, LiveFatigue


def test_the_streaming_count_is_the_batch_count_however_the_record_arrives():
    _, x = synthesize(Stress(sigma2=10.0), 100.0)
    ranges, counts = rainflow(x)
    for pieces in (1, 7, 501):
        rf = Rainflow()
        for piece in np.array_split(x, pieces):
            rf.add(piece)
        r, c = rf.counted()
        order, mine = np.lexsort((counts, ranges)), np.lexsort((c, r))
        assert r[mine] == pytest.approx(ranges[order]) and c[mine] == pytest.approx(counts[order])
    closed, _ = rf.counted(residue=False)
    assert closed.size == len(rf.ranges) < ranges.size  # the residue's half cycles come only at the end


def test_a_flat_stretch_and_a_repeated_sample_are_no_reversal():
    rf = Rainflow()
    rf.add(np.array([0.0, 1.0, 1.0, 1.0, -2.0, -2.0, 3.0, 0.0]))
    ranges, counts = rainflow(np.array([0.0, 1.0, -2.0, 3.0, 0.0]))
    r, c = rf.counted()
    assert sorted(zip(r, c, strict=True)) == sorted(zip(ranges, counts, strict=True))


def test_the_live_count_is_the_rainflow_of_the_stress_it_ran():
    run = LiveFatigue()
    for _ in range(15):
        run.advance(1.0)
    _, stress = run.stress_trace(1e9)
    ranges, counts = rainflow(stress)
    r, c = run.counted()
    assert c.sum() == pytest.approx(counts.sum()) and np.sort(r) == pytest.approx(np.sort(ranges))
    assert run.cycles() == pytest.approx(counts.sum())
    edges = np.linspace(0, 300, 31)
    assert run.histogram(edges).sum() == pytest.approx(counts[ranges < 300].sum())


def test_the_stress_and_its_damage_are_what_the_spectrum_says():
    run = LiveFatigue()
    run.settle()
    for _ in range(120):
        run.advance(1.0)
    p = run.prediction()
    _, stress = run.stress_trace(20.0)
    assert np.sqrt(np.mean(stress**2)) == pytest.approx(p.rates.sigma, rel=0.1)
    assert p.narrow_band > p.dirlik  # a wide band: the narrow-band formula's every crossing a cycle overcounts
    assert run.damage_rate() == pytest.approx(p.dirlik, rel=0.2)


def test_a_stiff_mount_narrows_the_band():
    wide, narrow = LiveFatigue().prediction(), LiveFatigue(Bracket(k_mount=4e6)).prediction()
    assert wide.rates.alpha2 < 0.85 < 0.95 < narrow.rates.alpha2
    assert narrow.narrow_band / narrow.dirlik == pytest.approx(1.0, abs=0.02)


def test_what_restarts_the_count():
    run = LiveFatigue()
    for _ in range(3):
        run.advance(1.0)
    cycles = run.cycles()
    run.set_curve(Curve(b=5.0))  # only weighs what's counted
    assert run.cycles() == cycles and run.counted_for() == pytest.approx(3.0, abs=0.01)
    run.set_bracket(replace(run.bracket, stress_per_newton=0.5))  # another bracket's stress
    assert run.cycles() == 0 and run.counted_for() == 0 and run.damage_rate() == 0
    run.advance(1.0)
    run.set_bracket(replace(run.bracket, payload=2.0))
    assert run.cycles() == 0 and run.random.jumps  # the live change booked, the run carried on
    run.advance(1.0)
    run.set_input(replace(run.input, level=0.04))
    assert run.cycles() == 0
    run.advance(1.0)
    run.reset()
    assert run.t == 0 and run.cycles() == 0
