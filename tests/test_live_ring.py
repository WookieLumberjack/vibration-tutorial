"""Variability's live ring (`view_models/live_ring.py`): the amplitudes settling onto `core/variability.forced`, the
tuned ring's traveling wave, a sweep's frequency and peaks, a blade's live change (state kept, the fit restarted),
and a frequency change keeping the drive's phase."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core.variability import Ring, forced, ring_modes
from vib_tutorial.view_models.live_ring import Drive, LiveRing


def run_to(live: LiveRing, seconds: float) -> LiveRing:
    while live.t < seconds:
        live.advance(min(5.0, seconds - live.t))
    return live


def test_the_amplitudes_settle_onto_the_steady_forced_response():
    ring = Ring(coupling=0.02, mistuning=0.01)
    f = float(ring_modes(ring)[0][4])
    live = LiveRing(ring, Drive(engine_order=3, freq=f, force=2.0))
    live.advance(1.0)
    early = live.amplitudes()
    run_to(live, 40.0)  # τ = 1/ζω ≈ 3.3 s
    late = live.amplitudes()
    exact = 2.0 * forced(ring, 3, np.array([f]))[0]
    assert early is not None and late is not None
    assert np.abs(late) == pytest.approx(exact, rel=2e-3)
    assert np.linalg.norm(np.abs(early) - exact) > 0.3 * np.linalg.norm(exact)
    assert live.h <= 1.0 / (40 * f) and live.drive_periods() >= 4


def test_the_tuned_rings_response_is_a_wave_traveling_round_it():
    ring = Ring()
    live = run_to(LiveRing(ring, Drive(engine_order=3, freq=16.5)), 30.0)
    X = live.amplitudes()
    assert X is not None
    assert np.abs(X) == pytest.approx(np.full(12, np.abs(X[0])), rel=1e-3)  # every blade alike
    step = np.angle(X[1:] / X[:-1])
    assert step == pytest.approx(np.full(11, 2 * np.pi * 3 / 12), abs=1e-3)  # the force's phase step


def test_a_sweep_carries_the_frequency_up_and_keeps_each_blades_peak():
    ring = Ring(coupling=0.02, mistuning=0.02)
    live = LiveRing(ring, Drive(engine_order=3, freq=15.5, sweep=0.02, to=17.0))
    run_to(live, 25.0)
    assert live.drive.freq == pytest.approx(16.0, abs=0.02 * live.h)
    assert live.edits == []  # the sweep's own change isn't a mark
    run_to(live, 80.0)
    assert live.drive.freq == 17.0  # held at the end
    steady = forced(ring, 3, np.linspace(15.5, 17.0, 3001)).max(axis=0)
    assert live.peaks == pytest.approx(steady, rel=0.2)  # slow beside the half-power band over τ: near steady
    assert int(np.argmax(live.peaks)) == int(np.argmax(steady))


def test_a_blades_spring_changes_live_keeping_the_state_and_restarting_the_fit():
    live = run_to(LiveRing(Ring(), Drive(freq=16.5)), 10.0)
    z = live.z.copy()
    live.set_blade(4, 0.05)
    assert live.z == pytest.approx(z) and live.changed_at == live.t and live.edits == [live.t]
    assert live.stiffnesses()[4] == pytest.approx(1.05e4) and live.amplitudes() is None
    assert not live.peaks.any()
    live.set_blade(4, 0.05)  # the same: nothing
    assert len(live.edits) == 1
    live.advance(1.0)
    assert live.amplitudes() is not None
    with pytest.raises(ValueError):
        live.set_ring(Ring(blades=8))
    with pytest.raises(ValueError):
        live.set_blade(0, -1.0)


def test_a_frequency_change_keeps_the_drives_phase():
    live = run_to(LiveRing(Ring(), Drive(freq=16.0)), 1.3)
    before = live.forces()
    live.set_drive(Drive(freq=17.0))
    live.advance(live.step_size())
    assert np.abs(live.forces() - before).max() < 2 * np.pi * 17.0 * live.step_size() + 1e-12
    assert live.changed_at == pytest.approx(1.3, abs=live.step_size())
