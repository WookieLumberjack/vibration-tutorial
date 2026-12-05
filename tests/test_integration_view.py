"""The Numerical integration page's view model (`view_models/integration.py`): its panels against the core, and the
spectral plots built from the runs."""

from __future__ import annotations

import math

import pytest

from vib_tutorial.core.integration import Load, Model, Scheme, simulate, spectral
from vib_tutorial.core.plain import from_plain, impure, to_plain
from vib_tutorial.view_models import integration as v
from vib_tutorial.view_models.integration import IntegrationTrial, SpectralRecorder
from vib_tutorial.view_models.live_integration import Drive, LiveIntegration

FRAME = 1 / 60


def run_for(live: LiveIntegration, seconds: float, recorder: SpectralRecorder | None = None) -> None:
    for _ in range(round(seconds / FRAME)):
        live.advance(FRAME)
        if recorder is not None:
            recorder.take(live)


def test_the_state_is_plain_and_sets_up_the_run():
    state = IntegrationTrial("", "", per_period=5.0, scheme_a=Scheme.RK4, stiffness=1600.0)
    assert from_plain(IntegrationTrial, to_plain(state)) == state
    live = v.live(state)
    assert live.h == pytest.approx(1 / (2 * math.pi * 40 / (2 * math.pi)) * 2 * math.pi / 5)  # T₁ = π/20 s
    assert live.schemes == (Scheme.RK4, Scheme.AVERAGE)


@pytest.mark.parametrize(
    "scheme, per", [(Scheme.CENTRAL, 3.2), (Scheme.AVERAGE, 1.0), (Scheme.HHT, 5.0), (Scheme.RK4, 5.0)]
)
def test_a_measurement_from_a_runs_steps_is_its_amplification_matrixs(scheme, per):
    O = 2 * math.pi / per
    x = simulate(scheme, Model(1.0, 1.0), Load(1.0), O, 20, -0.1)
    m = v.measure(x, O)
    s = spectral(scheme, O)
    assert m.radius == pytest.approx(s.radius, rel=1e-3) and m.period_error == pytest.approx(s.period_error, rel=1e-3)


def test_a_blown_run_is_measured_from_fewer_steps():
    O = 2 * math.pi / 3.0  # central difference past ωΔt = 2: real roots, no period
    x = simulate(Scheme.CENTRAL, Model(1.0, 1.0), Load(1.0), O, 5)
    assert v.measure(x, O) is None
    m = v.measure(x, O, blown=True)
    assert m is not None and m.radius == pytest.approx(spectral(Scheme.CENTRAL, O).radius, rel=1e-6)
    assert math.isnan(m.period_error)


def test_the_recorder_lands_a_point_a_change_and_fades_an_earlier_models():
    live, rec = LiveIntegration(), SpectralRecorder()
    run_for(live, 0.25, rec)  # 0.8 of a period: 8 steps
    assert rec.points == []
    run_for(live, 0.5, rec)
    assert len(rec.points) == 2 and [p.ratio for p in rec.points] == [pytest.approx(0.1)] * 2
    run_for(live, 1.0, rec)
    assert len(rec.points) == 2  # once a change
    live.set_step(live.h / 2)
    run_for(live, 0.6, rec)
    assert sorted(round(p.ratio, 6) for p in rec.points) == [0.05, 0.05, 0.1, 0.1]
    central = [p for p in rec.points if p.scheme is Scheme.CENTRAL]
    assert central[-1].measured.period_error == pytest.approx(spectral(Scheme.CENTRAL, 2 * math.pi * 0.05).period_error)
    live.set_model(Model(damping=4.0))
    view = v.spectral_view(v.TAB_PERIOD, live, rec, theory=False)
    assert [m.faded for m in view.points] == [True, True] and view.curves == ()


def test_a_forced_run_or_a_stiff_mode_isnt_measured():
    live, rec = LiveIntegration(drive=Drive(1.0, 2.0)), SpectralRecorder()
    run_for(live, 1.0, rec)
    assert rec.points == [] and "force" in v.spectral_view(v.TAB_RADIUS, live, rec, True).note
    live = LiveIntegration(Model(stiff_hz=100.0))
    run_for(live, 1.0, rec)
    assert rec.points == [] and "stiff mode" in v.measurable(live)


def test_the_spectral_view_draws_the_theory_when_asked_and_marks_the_step_mode_by_mode():
    live = LiveIntegration(Model(stiff_hz=50.0))
    view = v.spectral_view(v.TAB_RADIUS, live, SpectralRecorder(), theory=True)
    assert [c.name for c in view.curves] == [Scheme.CENTRAL.value, Scheme.AVERAGE.value]
    assert view.curves[0].role == "mode.0" and view.unit_line == 1.0 and len(view.steps) == 2
    f = live.model.frequencies_hz()
    assert view.steps == pytest.approx(tuple(f * live.h))
    assert not impure(view)


def test_the_trace_shows_the_true_motion_and_each_runs_steps_as_dots():
    live = LiveIntegration()
    run_for(live, 0.5)
    view = v.time_view(live)
    assert view.span == (0.0, pytest.approx(4 * live.h * 10)) and view.t.size > 90
    assert [d.role for d in view.dots] == ["mode.0", "mode.1"] and view.dots[0].t.size == 15
    run_for(live, 2.0)
    later = v.time_view(live)
    assert later.span[1] == pytest.approx(live.t) and later.t[0] >= later.span[0]
    errors = v.error_view(live)
    assert all(c.y.min() > 0 for c in errors.curves)
    assert not impure(later) and not impure(errors)


def test_the_body_shows_each_runs_masses_against_the_truth_or_blown_up():
    live = LiveIntegration(h=2 * math.pi / 20 / 3.0)
    run_for(live, 3.0)
    body = v.body_view(live)
    assert body.bodies[0].x is None and body.bodies[0].blew_at is not None and body.bodies[1].x is not None
    assert body.true.size == 1 and not impure(body)


def test_each_schemes_row_says_how_it_does_at_this_step():
    live = LiveIntegration(h=2 * math.pi / 20 / 3.0)
    run_for(live, 3.0)
    central, average = v.scheme_rows(live)
    assert "<b>unstable</b> at mode 1" in central.text and "blew up" in central.text
    assert "ρ = 1" in average.text and "% long" in average.text
    assert v.limit_text((Scheme.CENTRAL, Scheme.EULER)) == (
        "Stable while Central difference ωΔt ≤ 2. Explicit Euler is unstable at every Δt."
    )
    assert "3.183 Hz" in v.info(Model()) and "10 steps a period" in v.step_text(Model(), 2 * math.pi / 200)
