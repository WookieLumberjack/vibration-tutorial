"""bearings_page's readiness entry (Bearings, rebuilt; see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _bearings_views(state):
    from vib_tutorial.course.bearings_trials import SHAKE, TRIP
    from vib_tutorial.view_models import bearings as v
    from vib_tutorial.view_models.free_body import ArrowScale
    from vib_tutorial.view_models.live_bearing import LiveBearing

    system = state.system()
    live = LiveBearing(system, 0.0)
    live.trip = TRIP
    live.set_speed(state.running_rpm())
    if state.shaking:
        live.shake(SHAKE, state.shake_hz)
    live.advance(1.0)
    film = v.fluid_film(live, True)
    return (
        v.body(live),
        v.free_body(live, ArrowScale(1.0)),
        v.strip(live, 5.0),
        film,
        v.coefficients(film),
        v.magnetic(live, True),
        v.readout(live),
        v.element_names(system),
        v.element_boxes(system, state.element),
    )


def ready() -> Ready:
    from vib_tutorial.course import bearings_trials
    from vib_tutorial.course.bearings_trials import BearingsTrial

    return Ready(
        "bearings_page",
        lambda: BearingsTrial(),
        lambda setup: BearingsTrial(**setup),
        _bearings_views,
        lambda: bearings_trials.TRIALS,
        lambda: bearings_trials.PROBLEMS,
        qt_free_notes=True,
    )
