"""Model updating's live run (`view_models/live_updating.py`): both chains' steady response against their FRFs, the
structure a quarter period behind the force at its resonance and a stiff model less, a grip's live change, the
updating's steps against `core/model_updating.update`, a change of mode keeping the drive's phase, and another chain
starting again."""

from __future__ import annotations

import numpy as np
import pytest

from vib_tutorial.core import model_updating as mu
from vib_tutorial.core.modal import frf, modal_analysis
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.model_updating import Errors, Kind, Source, measure, update
from vib_tutorial.view_models.live_updating import Drive, LiveUpdating, Updating

CHAIN = ChainSystem.uniform()
STIFF = Errors(np.ones(4), np.array([1.0, 1.0, 1.3, 1.0]), np.ones(4))  # k3 30 % too stiff


def exact_test(system: ChainSystem = CHAIN) -> mu.Test:
    """The structure's own modes, every mass a sensor: the drive sits exactly on each resonance."""
    result = modal_analysis(system)
    modes = [mu.TestMode(m.fn_hz, m.zeta_modal, m.shape.astype(complex)) for m in result.modes]
    return mu.Test(Source.EXACT, modes, np.ones(system.n, dtype=bool))


def steady(live: LiveUpdating, seconds: float = 150.0) -> LiveUpdating:
    while live.t < seconds:
        live.advance(10.0)
    return live


def test_both_chains_settle_to_their_frfs_at_the_drive():
    live = steady(LiveUpdating(CHAIN, STIFF, exact_test(), Drive(mode=1, force=2.0)))
    p = live.phasors()
    assert p is not None and p.periods == 4
    f = np.array([live.freq])
    for system, X in ((CHAIN, p.structure), (STIFF.model(CHAIN), p.model)):
        exact = -1j * 2.0 * frf(system, f, 0)[0]  # the force's phasor is −iF
        assert X == pytest.approx(exact, rel=2e-3, abs=1e-4 * np.abs(exact).max())


def test_the_structure_is_a_quarter_period_behind_at_resonance_and_a_stiff_model_less():
    live = steady(LiveUpdating(CHAIN, STIFF, exact_test()))
    p = live.phasors()
    top = int(np.argmax(np.abs(p.structure)))
    behind = np.degrees(np.angle(p.structure[top] / -1j))  # from the force
    assert behind == pytest.approx(-90.0, abs=3.0)
    model = np.degrees(np.angle(p.model[top] / -1j))
    assert -90.0 < model < -10.0, "mode 1 above the drive: the model follows the force more closely"
    assert abs(p.model[top]) < 0.7 * abs(p.structure[top])  # 2.2 % off, ζ 1.74 %: 0.64


def test_a_grip_changes_the_model_live_and_the_structure_runs_on():
    live = LiveUpdating(CHAIN, STIFF, exact_test())
    live.advance(20.0)
    n = live.n
    v_model, v_structure = live.z[3 * n :].copy(), live.z[n : 2 * n].copy()
    heavier = STIFF.model(CHAIN)
    heavier = ChainSystem(heavier.masses * np.array([1.0, 1.5, 1.0, 1.0]), heavier.stiffness, heavier.damping)
    live.set_model(heavier)
    assert live.errors.mass[1] == pytest.approx(1.5) and live.errors.stiffness[2] == pytest.approx(1.3)
    assert live.z[3 * n + 1] == pytest.approx(v_model[1] / 1.5)  # the momentum kept
    assert np.array_equal(live.z[n : 2 * n], v_structure) and live.edits == [live.t] and live.changed_at == live.t
    assert live.phasors() is None  # nothing at the drive since the change yet
    live.advance(10.0)
    assert live.phasors() is not None and live.model.masses[1] == pytest.approx(1.5)


def test_each_update_press_is_one_step_of_the_whole_run():
    test = measure(CHAIN, Source.EXACT, np.ones(4, dtype=bool), seed=1)
    live = LiveUpdating(CHAIN, STIFF, test, updating=Updating(kinds=(Kind.SPRING,), regularization=0.5))
    live.advance(5.0)
    for _ in range(3):
        live.update_step()
        live.advance(1.0)
    whole = update(CHAIN, STIFF, test, live.params, regularization=0.5, iterations=3)
    assert len(live.history) == len(whole.history) == 4
    for mine, theirs in zip(live.history, whole.history, strict=True):
        assert mine.theta == pytest.approx(theirs.theta) and mine.cost == pytest.approx(theirs.cost)
    assert live.errors.stiffness == pytest.approx(whole.errors.stiffness) and len(live.edits) == 3
    live.set_errors(STIFF)  # by hand: the updating starts again from here
    assert live.history == [] and live.start is live.errors


def test_another_mode_moves_the_drive_without_a_jump_and_another_chain_starts_again():
    live = LiveUpdating(CHAIN, Errors.none(4), exact_test())
    live.advance(3.0)
    before = live.force
    live.set_drive(Drive(mode=2))
    live.advance(live.step_size())
    assert live.freq == pytest.approx(modal_analysis(CHAIN).modes[2].fn_hz)
    assert abs(live.force - before) < 2 * np.pi * live.freq * live.step_size() * live.drive.force
    three = ChainSystem.uniform(3)
    live.set_structure(three, exact_test(three))
    assert live.t == 0 and live.n == 3 and not live.z.any() and live.errors.mass.size == 3 and live.drive.mode == 2
