"""The Numerical integration page's live run (`view_models/live_integration.py`): the true motion and two schemes
stepping it, changed as they run."""

from __future__ import annotations

import math

import numpy as np
import pytest

from vib_tutorial.core.integration import SCHEMES, Load, Model, Scheme, simulate
from vib_tutorial.view_models.live_integration import COL, Drive, LiveIntegration, period

FRAME = 1 / 60


def run_for(live: LiveIntegration, seconds: float) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)


def steps(live: LiveIntegration, i: int) -> tuple[np.ndarray, np.ndarray]:
    b = live.steps[i]
    return b.t[: b.size], b.y[: b.size]


@pytest.mark.parametrize("scheme", SCHEMES)
def test_a_run_steps_as_simulate_does(scheme):
    live = LiveIntegration(schemes=(scheme, Scheme.FOH))
    run_for(live, 1.0)
    t, y = steps(live, 0)
    reference = simulate(scheme, Model(), Load(), live.h, t.size)[1:]
    n = min(int(np.isfinite(reference).sum()), t.size)
    np.testing.assert_allclose(y[:n, COL["x"]], reference[:n], atol=1e-15)
    np.testing.assert_allclose(t, live.h * np.arange(1, t.size + 1), rtol=1e-12)


def test_the_true_motion_is_the_closed_form_and_the_exact_update_lands_on_it():
    live = LiveIntegration(Model(damping=1.0), schemes=(Scheme.FOH, Scheme.RK4))
    run_for(live, 0.5)
    w = math.sqrt(400 - 0.25)  # ω_d, ζω = 0.5
    t, y = live.record.t[: live.record.size], live.record.y[: live.record.size]
    np.testing.assert_allclose(y[:, 0], 0.01 * np.exp(-0.5 * t) * (np.cos(w * t) + 0.5 / w * np.sin(w * t)), atol=1e-12)
    assert np.abs(steps(live, 0)[1][:, COL["error"]]).max() < 1e-14  # free motion: e^{AΔt} is exact


def test_a_new_step_carries_each_run_on_from_its_last():
    live = LiveIntegration()
    run_for(live, 0.3)
    last = live.runs[0].t
    live.set_step(live.h / 3)
    run_for(live, 0.1)
    t, _ = steps(live, 0)
    after = t[t > last]
    assert after[0] == pytest.approx(last + live.h) and np.diff(after) == pytest.approx(live.h)
    assert live.edits == [pytest.approx(0.3)]


def test_a_live_change_keeps_x_and_the_momentum_and_the_exact_update_still_lands_on_the_truth():
    live = LiveIntegration(schemes=(Scheme.FOH, Scheme.AVERAGE))
    run_for(live, 0.2)
    before = live.true_state(live.t)[0]
    h = live.h
    live.set_model(Model(mass=4.0))  # four times the mass: the speed a quarter
    after = live.true_state(live.t)[0]
    assert after[0] == pytest.approx(before[0]) and after[1] == pytest.approx(before[1] / 4)
    # the exact update, caught up to the change, lands on the truth with it; Δt is kept in seconds
    assert live.runs[0].t == pytest.approx(live.t) and live.runs[0].v == pytest.approx(after[1:]) and live.h == h
    live.set_model(Model(mass=4.0, stiffness=1600.0))  # a spring change: x and v kept
    assert live.true_state(live.t)[0] == pytest.approx(after)
    run_for(live, 0.5)
    t, y = steps(live, 0)
    assert np.abs(y[t > 0.2, COL["error"]]).max() < 1e-12


def test_a_stiff_mode_hung_on_starts_with_the_first_mass():
    live = LiveIntegration()
    run_for(live, 0.1)
    x, v = live.true_state(live.t)[0]
    live.set_model(Model(stiff_hz=100.0))
    assert live.true_state(live.t)[0] == pytest.approx([x, x, v, v])
    assert live.runs[0].x.size == 2
    run_for(live, 0.1)
    assert np.isfinite(live.record.y[live.record.size - 1]).all()  # x₂ sampled too


def test_past_its_limit_a_run_blows_up_and_a_pluck_starts_it_again():
    live = LiveIntegration(h=period(Model()) / 3.0)  # central difference at ωΔt = 2.09
    run_for(live, 3.0)
    assert live.runs[0] is None and live.blew_at[0] is not None and live.runs[1] is not None
    t, y = steps(live, 0)
    assert abs(y[-1, COL["x"]]) > 50 * 0.01 and t[-1] == pytest.approx(live.blew_at[0])
    live.hold(0.005)
    assert live.advance(0.5) == 0 and live.x == pytest.approx(0.005)  # held: the clock stops
    live.let_go()
    assert live.runs[0] is not None and live.blew_at[0] is None and live.run_x(0)[0] == pytest.approx(0.005)


def test_a_new_scheme_starts_from_the_true_motion_and_leaves_the_other_be():
    live = LiveIntegration(schemes=(Scheme.EULER, Scheme.AVERAGE))
    run_for(live, 0.4)
    other = live.runs[1]
    live.set_schemes((Scheme.RK4, Scheme.AVERAGE))
    assert live.runs[1] is other and live.steps[0].size == 0
    assert live.run_x(0) == pytest.approx(live.true_state(live.t)[0, :1])
    assert live.changed_at == [pytest.approx(0.4), 0.0]


def test_the_drive_joins_on_with_no_jump():
    live = LiveIntegration(drive=Drive(1.0, 2.0), x0=0.0)
    run_for(live, 0.3)
    before = live.force(live.t)[0]
    live.set_drive(Drive(1.0, 5.0))
    assert live.force(live.t)[0] == pytest.approx(before)
    assert live.true_state(live.t)[0, 0] == pytest.approx(live.record.y[live.record.size - 1, 0], abs=2e-4)


def test_a_fine_step_runs_slower_rather_than_stepping_too_far():
    live = LiveIntegration(h=1e-6)
    live.advance(1.0)
    assert live.t == pytest.approx(0.02) and live.steps[0].size == 20_000
