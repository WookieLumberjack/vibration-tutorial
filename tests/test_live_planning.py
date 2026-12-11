"""Test planning's live run (`view_models/live_planning.py`): the steps against the exact steady response, the ODS
settling onto H(Ω)F as the transient dies, a grip's live change (momentum kept, the ODS restarted), a frequency
change keeping the drive's phase, and the measured ODS's ratios to the reference."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.test_planning import ods, undamped_modes
from vib_tutorial.view_models.live_planning import Drive, LivePlanning

EIGHT = ChainSystem(np.ones(8), np.full(8, 1000.0), np.ones(8))  # the trials' chain


def steady(live: LivePlanning, seconds: float) -> LivePlanning:
    while live.t < seconds:
        live.advance(10.0)
    return live


def test_the_ods_settles_onto_the_exact_response():
    hz = undamped_modes(EIGHT)[0][1]  # mode 2
    live = LivePlanning(EIGHT, Drive(mass=7, freq=hz, force=2.0))
    live.advance(1.0)
    early = live.ods()
    exact = -1j * 2.0 * ods(EIGHT, 7, hz)  # the force's phasor is −iF
    steady(live, 200.0)
    late = live.ods()
    assert early is not None and late is not None
    assert np.linalg.norm(late - exact) < 2e-3 * np.linalg.norm(exact)
    assert np.linalg.norm(early - exact) > 0.3 * np.linalg.norm(exact)  # the transient, at first
    assert live.periods() >= 4 and live.h <= 1.0 / (40 * hz)


def test_a_grip_changes_the_chain_live_keeping_momentum_and_restarting_the_ods():
    live = LivePlanning(EIGHT, Drive(mass=7, freq=1.842))
    live.advance(20.0)
    n = live.n
    v = live.z[n:].copy()
    x = live.x.copy()
    heavier = ChainSystem(EIGHT.masses * np.r_[1, 1, 2, 1, 1, 1, 1, 1], EIGHT.stiffness, EIGHT.damping)
    live.set_system(heavier)
    assert live.changed_at == live.t and live.edits == [live.t]
    assert live.x == pytest.approx(x)
    assert live.z[n + 2] == pytest.approx(v[2] / 2)  # m3's momentum kept
    assert live.ods() is None  # nothing since the change yet
    live.advance(2.0)
    assert live.ods() is not None
    live.set_system(heavier)  # the same: nothing changes
    assert live.edits == [20.0]
    with pytest.raises(ValueError):
        live.set_system(ChainSystem.uniform(3))


def test_a_frequency_change_keeps_the_drives_phase():
    live = LivePlanning(EIGHT, Drive(mass=0, freq=1.0))
    live.advance(3.3)
    before = live.force
    live.set_drive(Drive(mass=0, freq=1.5))
    live.advance(live.step_size())
    assert abs(live.force - before) < 2 * np.pi * 1.5 * live.step_size() * 1.0 + 1e-12
    assert live.changed_at == pytest.approx(3.3, abs=live.step_size())


def test_the_measured_ods_is_the_sensors_over_the_reference():
    live = steady(LivePlanning(EIGHT, Drive(mass=3, freq=1.842)), 150.0)
    live.set_sensors(np.array([0, 1, 0, 0, 1, 0, 0, 1], dtype=bool))
    live.set_reference(7)
    T = live.measured()
    X = live.ods()
    assert T is not None and X is not None
    assert T[7] == pytest.approx(1.0) and T[1] == pytest.approx(X[1] / X[7])
    assert np.isnan(T[0]) and np.isnan(T[3])
    assert live.edits == []  # the sensors are where it's read, not the physics
    live.set_reference(99)
    assert live.reference == 7
