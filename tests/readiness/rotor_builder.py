"""rotor_builder_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _builder_views(state):
    from vib_tutorial.view_models import rotor_builder as v

    run = v.live(state)
    if run is not None:
        run.advance(0.05)
    display = v.Display()
    sweep = v.swept(state.rotor, 3000.0)
    curve = v.steady(state.rotor, 3000.0)
    rpm = run.rpm if run is not None else state.rpm
    return (
        v.summary(state.rotor, rpm),
        v.mode_rows(state.rotor, rpm),
        v.side_view(state, run, display, 0.2),
        v.whirl_view(run),
        v.free_body(state, run, display),
        v.campbell_view(state, sweep, rpm) if not isinstance(sweep, str) else sweep,
        v.response_view(state, run, None if isinstance(curve, str) else curve, None),
        v.assembly_view(state, rpm),
    )


def ready() -> Ready:
    from vib_tutorial.course import rotor_builder_trials
    from vib_tutorial.view_models.rotor_builder import BuilderState

    return Ready(
        "rotor_builder_page",
        lambda: BuilderState("", ""),
        lambda setup: BuilderState("", "", **setup),
        _builder_views,
        lambda: rotor_builder_trials.TRIALS,
        lambda: rotor_builder_trials.PROBLEMS,
        qt_free_notes=True,
    )
