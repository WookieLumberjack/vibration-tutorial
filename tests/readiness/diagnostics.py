"""diagnostics_page's readiness entry (Machinery diagnostics, rebuilt; see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _diagnostics_views(state):
    from vib_tutorial.course.diagnostics_trials import TRIP
    from vib_tutorial.view_models import diagnostics as v
    from vib_tutorial.view_models.live_machine import LiveMachine

    live = LiveMachine(state.shaft, state.casing())
    live.trip = TRIP
    live.set_speed(state.rpm)
    if state.run:
        live.queue_run_up(state.run_to, state.run_s)
    live.advance(0.6)
    return (
        v.body(live),
        v.body(live, 0.3),
        v.strip(live),
        v.run_up(live),
        v.gear_bearing(live, state.band(), state.view),
        v.shaft(live),
        v.readout(live),
    )


def ready() -> Ready:
    from vib_tutorial.course import diagnostics_trials
    from vib_tutorial.course.diagnostics_trials import DiagnosticsTrial

    return Ready(
        "diagnostics_page",
        lambda: DiagnosticsTrial(),
        lambda setup: DiagnosticsTrial(**setup),
        _diagnostics_views,
        lambda: diagnostics_trials.TRIALS,
        lambda: diagnostics_trials.PROBLEMS,
        qt_free_notes=True,
    )
