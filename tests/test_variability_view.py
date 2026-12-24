"""Variability's view model (`view_models/variability.py`): the opening resolved, the drive (dwell, sweep, a sweep
going on), a blade set by hand and a pattern rolled, the live response settling onto the steady one, the pictures
and tabs drawn, and the ring trials' notes (the scatter trials' are in `tests/numbers/test_numbers_variability.py`)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core.variability import Ring, forced
from vib_tutorial.course.variability_trials import OPENING, TRIALS
from vib_tutorial.view_models import variability as v


def trial(name: str) -> v.VariabilityState:
    return next(t for t in TRIALS if t.name.startswith(name))


def run_to(live, seconds: float):
    while live.t < seconds:
        live.advance(min(5.0, seconds - live.t))
    return live


def test_the_opening_dwells_at_the_engine_orders_tuned_resonance():
    s = v.resolve(OPENING)
    assert (s.blades, s.engine_order, s.blade, s.mode, s.pattern) == (12, 3, 0, 1, ())
    r = v.ring(s)
    assert s.hz == round(r.blade_hz * math.sqrt(1 + 4 * 0.05 * 0.5), 3) == 16.692
    assert v.resolve(s) == s
    assert v.resolve(v.VariabilityState("", "", blades=4, engine_order=9, blade=7, mode=6)).engine_order == 2
    d = v.drive(s)
    assert d.sweep == 0 and d.freq == s.hz and d.engine_order == 3


def test_a_sweep_runs_through_the_band_and_goes_on_through_a_change():
    s = v.resolve(v.VariabilityState("", "", sweep=True, coupling=2.0))
    lo, hi = v.sweep_span(v.ring(s))
    d = v.drive(s)
    assert (d.freq, d.to, d.sweep) == (lo, hi, v.SWEEP_RATE) and lo < 15.9 < 16.54 < hi
    live = run_to(v.live(s), 20.0)
    f = live.drive.freq
    assert f == pytest.approx(lo + 20.0 * v.SWEEP_RATE, abs=1e-3)
    v.configure(live, replace_state(s, mistuning=1.0))  # the pattern changes: marked, but the sweep goes on
    assert live.drive.freq == f and live.edits == [live.t]
    v.configure(live, replace_state(s, mistuning=1.0, sweep=False))
    assert live.drive.sweep == 0 and live.drive.freq == s.hz


def replace_state(s, **fields):
    from dataclasses import replace

    return v.resolve(replace(s, **fields))


def test_a_blade_set_by_hand_and_a_pattern_rolled():
    s = v.resolve(v.VariabilityState("", "", mistuning=2.0))
    d = v.deltas(s)
    assert d.std() > 0 and abs(d.mean()) < 1e-12
    hand = v.with_blade(s, 4, -3.0)
    assert len(hand.pattern) == 12 and hand.pattern[4] == -3.0 and hand.blade == 4
    assert v.deltas(hand)[4] == -0.03 and np.delete(v.deltas(hand), 4) == pytest.approx(np.delete(d, 4))
    rolled = v.rolled(hand)
    assert rolled.pattern == () and rolled.seed == 2 and not np.allclose(v.deltas(rolled), d)
    assert v.pattern_cov(np.array([0.03, -0.03])) == pytest.approx(3.0)


def test_the_blades_responses_settle_onto_the_steady_ones():
    s = v.resolve(trial("Mistune one blade"))
    live = v.live(s)
    assert v.blades_view(live).empty and "Waiting" in v.readout(live, v.blades_view(live))
    run_to(live, 2.0)
    early = v.blades_view(live)
    assert early.error > v.SETTLED and "Building" in v.readout(live, early)
    run_to(live, 40.0)  # τ = 1/ζω ≈ 3.3 s
    late = v.blades_view(live)
    exact = forced(v.ring(s), 3, np.array([s.hz]), v.deltas(s))[0] / v.tuned_amplitude(v.ring(s), 3, s.hz)
    assert late.error < v.SETTLED and late.bars.y == pytest.approx(exact, rel=2e-3)
    text = v.readout(live, late)
    assert text.startswith("Settled.") and "Blade 2 answers 1.45 times" in text and "the least 0.5 times" in text


def test_a_sweeps_bars_are_each_blades_peak_over_the_tuned_peak():
    s = v.resolve(v.VariabilityState("", "", sweep=True))
    live = v.live(s)
    lo, hi = v.sweep_span(v.ring(s))
    run_to(live, (hi - lo) / v.SWEEP_RATE + 10.0)
    bv = v.blades_view(live)
    assert bv.sweeping and live.drive.freq == hi
    assert bv.bars.y == pytest.approx(np.full(12, 0.93), abs=0.02)  # tuned: every blade alike, a sweep's 93 %
    assert "swept to the end" in v.readout(live, bv) and "93 %" in v.readout(live, bv)


def test_the_pictures_and_tabs():
    s = v.resolve(trial("Mistune one blade"))
    live = run_to(v.live(s), 10.0)
    p = v.ring_picture(live, 50.0, 1)
    assert p.masses.x.size == 12 and len(p.heat) == 12 and max(p.heat) == 1.0
    assert p.heat[1] == 1.0 and p.heat[0] < 0.4  # blade 2 takes most, the soft blade 1 little
    assert [name for name, *_ in p.spots] == ["blade"] * 12 + ["coupling"]
    assert np.hypot(p.picked.x[0], p.picked.y[0]) == pytest.approx(v.BLADE_R, abs=v.MAX_SWING)
    assert np.isnan(p.springs.x).sum() == 12 and np.isnan(p.couplings.x).sum() == 12
    fb = v.free_body(live, 0)
    assert [a.name for a in fb.arrows] == ["spring", "coupling behind", "coupling ahead", "damper", "drive"]
    assert fb.net.value == pytest.approx(sum(a.value for a in fb.arrows))
    tv = v.trace(live, 0)
    assert tv.tuned == pytest.approx(v.tuned_amplitude(v.ring(s), 3, s.hz)) and tv.picked.x.size
    mv = v.modes_view(live.ring, live.deltas, 1)
    assert mv.n == 12 and "the blades 1.4 % RMS apart" in mv.note
    fv = v.forced_view(live.ring, live.deltas, 3)
    assert len(fv.blades) == 12 and fv.now.y[0] > fv.mean.y.max() and fv.bound == pytest.approx(2.23, abs=0.005)
    two = v.live(v.resolve(v.VariabilityState("", "", blades=2, engine_order=1)))
    run_to(two, 1.0)
    assert [a.name for a in v.free_body(two, 0).arrows] == ["spring", "coupling", "damper", "drive"]
    assert len(v.ring_picture(two, 1.0, 0).spots) == 3


def test_the_ring_trials_notes():
    """The ring trials' numbers: the steady response's, which the live run settles onto."""
    tuned = v.resolve(trial("A tuned bladed disk"))
    assert tuned.hz == 16.692
    one = v.resolve(trial("Mistune one blade"))
    assert one.hz == 16.231 and one.pattern[0] == -5.0
    r = v.ring(one)
    x = forced(r, 3, np.array([one.hz]), v.deltas(one))[0] / v.tuned_amplitude(r, 3, one.hz)
    assert (x[0], x[1], int(np.argmax(x))) == pytest.approx((0.50, 1.45, 1), abs=0.005)
    swept = v.resolve(trial("Forced response"))
    assert swept.sweep and v.drive(swept).sweep == v.SWEEP_RATE
    assert Ring(coupling=0.02).blade_hz == pytest.approx(15.915, abs=5e-4)
