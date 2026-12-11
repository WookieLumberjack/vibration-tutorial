"""Model updating's view model (`view_models/updating.py`): the panels on the live run, and every trial's claim
checked on the run it sets going (the test measured with the page's first seed, `SEED`)."""

from __future__ import annotations

import math
from functools import cache

import numpy as np
import pytest

from vib_tutorial.core.modal import mac_matrix, modal_analysis
from vib_tutorial.core.model import ChainSystem
from vib_tutorial.core.model_updating import Kind, Source
from vib_tutorial.course.updating_trials import OPENING, TRIALS
from vib_tutorial.view_models import updating as v

CHAIN = ChainSystem.uniform()


def trial(name: str) -> v.UpdatingState:
    return next(t for t in TRIALS if t.name.startswith(name))


def run(t: v.UpdatingState, seconds: float = 120.0):
    live = v.live(v.resolve(t, CHAIN))
    while live.t < seconds:
        live.advance(10.0)
    return live


@cache
def updated(name: str, presses: int = 5):
    live = run(trial(name), 20.0)
    for _ in range(presses):
        live.update_step()
        live.advance(1.0)
    return live, np.array([line.curve.y[-1] for line in v.updating_view(live).factors])


def shifts(state: v.UpdatingState) -> list[float]:
    exact = modal_analysis(CHAIN)
    model = modal_analysis(state.errors(4).model(CHAIN))
    return [round(100 * (a.fn_hz / b.fn_hz - 1), 1) for a, b in zip(model.modes, exact.modes, strict=True)]


def test_the_opening_drives_both_chains_and_the_panels_are_drawn():
    live = run(OPENING)
    s = v.resolve(OPENING, CHAIN)
    assert s.spring_factors == (1.0, 1.0, 1.3, 1.0) and s.changes == () and live.test.source is Source.EXACT
    assert shifts(OPENING) == [2.2, 4.1, 0.6, 6.6]
    assert "4 of 4 modes, at 4 sensors" in v.info(live) and "test mode 1" in v.info(live)
    d = v.chain_views(live)
    assert d.peak > 0 and d.structure.force == d.model.force == live.force and d.sensors == (0, 1, 2, 3)
    text = v.readout(live)
    assert "less behind than the structure: its mode is above the drive" in text
    body = v.free_body(live, 0)
    assert body.net.value == pytest.approx(live.model.masses[0] * _acceleration(live, 0), rel=1e-6, abs=1e-9)
    assert [a.name for a in body.arrows][-1] == "drive" and "drive" not in [a.name for a in v.free_body(live, 2).arrows]
    tv = v.trace(live, 3)
    assert tv.structure.x.size and tv.top > 0
    c = v.correlation_view(live)
    assert (
        len(c.rows) == 4
        and all(len(r) == len(v.HEADERS) for r in c.rows)
        and c.mac.boxes == ((0, 0), (1, 1), (2, 2), (3, 3))
    )
    assert "+6.54 %" in c.note and c.errors.y.size == 4
    sv = v.sensors_view(live)
    assert (
        sv.auto.values.shape == (4, 4) and sv.comac.x.tolist() == [1.0, 2.0, 3.0, 4.0] and "Lowest at" in sv.comac_note
    )
    u = v.updating_view(live)
    assert not u.factors and "Press <i>Update</i>" in u.note and u.sensitivity.values.shape == (4, 4)


def _acceleration(live, i: int) -> float:
    """The model's mass i's acceleration now, from its equations of motion."""
    from vib_tutorial.core.model import state_space

    A, B = state_space(live.model)
    n = live.n
    a = A @ live.z[2 * n :] + B[:, 0] * live.force
    return float(a[n + i])


def test_a_mass_too_heavy_lags_further_and_lowers_every_frequency():
    t = trial("One mass 20 %")
    assert shifts(t) == [-1.8, -3.2, -0.5, -3.5] and "1.8, 3.2, 0.5 and 3.5 %" in t.note
    assert "further behind than the structure" in v.readout(run(t))


def test_a_uniform_error_leaves_the_shapes():
    t = trial("Every spring 10 %")
    assert shifts(t) == [-5.1] * 4 and "−5.1 %" in t.note
    c = run(t).correlation()
    assert min(c.macs.diagonal()) > 0.99


def test_doubled_dampers_swing_in_step_but_smaller_and_update_back():
    t = trial("Dampers twice")
    doubled = modal_analysis(t.errors(4).model(CHAIN))
    exact = modal_analysis(CHAIN)
    assert [m.damped.zeta / e.damped.zeta for m, e in zip(doubled.modes, exact.modes, strict=True)] == pytest.approx(
        [2.0] * 4
    )
    assert "in step with the structure but smaller" in v.readout(run(t))
    live, f = updated("Dampers twice")
    assert np.max(np.abs(f - 1)) < 0.15 and "15 %" in t.note and live.updating.kinds == (Kind.DAMPER,)


def test_two_sensors_alias_modes_2_and_4():
    t = trial("Two sensors")
    live = run(t)
    assert live.test.sensors.tolist() == [True, False, False, True]
    c = live.correlation()
    assert c.auto_mac[1, 3] == pytest.approx(0.94, abs=0.03)  # with the test's noise
    shapes = np.column_stack([m.damped.shape for m in modal_analysis(CHAIN).modes])[[0, 3]]
    assert mac_matrix(shapes, shapes)[1, 3] == pytest.approx(0.91, abs=0.005) and "0.91 without noise" in t.note
    assert "test modes 2 and 4. At 2 sensors" in v.sensors_view(live).auto_note


def test_no_error_leaves_the_tests_own_noise_and_swings_in_step():
    t = trial("No error")
    live = run(t)
    c = live.correlation()
    assert max(abs(p.error) for p in c.pairs) < 0.003 and c.pairs[2].mac == pytest.approx(0.92, abs=0.005)
    assert "0.3 %" in t.note and "0.92" in t.note and "in step with the structure:" in v.readout(live)


def test_updating_finds_the_stiff_spring_in_a_few_presses():
    t = trial("Update: find")
    live, f = updated("Update: find")
    assert f[2] == pytest.approx(1.02, abs=0.005) and np.max(np.abs(f - 1)) < 0.035
    assert "1.30 to 1.02" in t.note and "3.5 %" in t.note
    _, three = updated("Update: find", 3)
    assert three == pytest.approx(f, abs=0.002)  # "a few presses"
    assert "k3, 1.3 → 1.02" in v.updating_view(live).note
    before = run(t, 100.0).phasors()
    assert np.angle(before.model[-1] / before.structure[-1]) > math.radians(45)  # well ahead, at m4
    closer = run(t, 20.0)
    for _ in range(4):
        closer.update_step()
    while closer.t < 200.0:
        closer.advance(10.0)
    after = closer.phasors()
    assert (
        -math.radians(25) < np.angle(after.model[-1] / after.structure[-1]) < -math.radians(5)
    )  # a little behind: the hammer test's own error


def test_masses_too_leave_a_direction_the_data_cant_see():
    t = trial("Update: masses")
    live, f = updated("Update: masses")
    assert np.all((f > 1.015) & (f < 1.045)) and "2 to 4 % high" in t.note
    assert "1 direction in the parameters changes nothing" in v.updating_view(live).note


def test_regularization_holds_the_spring():
    t = trial("Update: regularized")
    _, f = updated("Update: regularized")
    assert f[2] == pytest.approx(1.29, abs=0.005) and "1.29" in t.note


def test_a_state_round_trips_and_resolves_its_sensors():
    s = v.resolve(v.UpdatingState("", "", sensors=(0, -1), kinds=(Kind.MASS, Kind.SPRING)), CHAIN)
    assert s.sensors == (0, 3) and s.kinds == (Kind.SPRING, Kind.MASS)
    assert v.resolve(s, CHAIN) == s
    assert v.resolve(v.UpdatingState("", "", sensors=(0, 1, 2, 3)), CHAIN).sensors == ()
