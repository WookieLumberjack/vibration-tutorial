"""rotor_measurements_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _measurement_views(state):
    from vib_tutorial.course.rotor_builder_trials import OPENING_ROTOR
    from vib_tutorial.course.rotor_measurements_trials import SPLIT_TOP
    from vib_tutorial.view_models import rotor_measurements as v

    rotor = state.rotor or OPENING_ROTOR
    top = state.top_rpm or SPLIT_TOP
    fast = state.with_(accel=2000.0, decel=2000.0)
    run = v.live(fast, rotor, top)
    assert run is not None, "the opening rotor can be measured"
    early = (v.end_view(run, 0), v.waves(run, 0, 0.5), v.readout(run, fast))
    while not run.finished:
        run.advance(2.0)
    fit = v.fit_view(run, fast)
    return (
        *early,
        v.compatibility_text(v.compatible(rotor, top)),
        v.end_view(run, 0, at=run.t - 0.1, span=0.5),
        v.bode(run, fast),
        v.polar(run, fast),
        fit,
        v.mac_view(run, fast, fit.found),
        v.readout(run, fast),
    )


def ready() -> Ready:
    from vib_tutorial.course import rotor_measurements_trials
    from vib_tutorial.view_models.rotor_measurements import MeasureState

    return Ready(
        "rotor_measurements_page",
        lambda: MeasureState("", ""),
        lambda setup: MeasureState("", "", **setup),
        _measurement_views,
        lambda: rotor_measurements_trials.TRIALS,
        lambda: rotor_measurements_trials.PROBLEMS,
        qt_free_notes=True,
    )
