"""rotor_page's readiness entry (the Jeffcott rotor, rebuilt; see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _jeffcott_views(state):
    from vib_tutorial.view_models import jeffcott as v
    from vib_tutorial.view_models.free_body import ArrowScale
    from vib_tutorial.view_models.live_rotor import LiveRotor

    system = state.system()
    live = LiveRotor(system, 0.0)
    live.set_speed(state.running_rpm())
    live.advance(1.0)
    live.tap()
    live.advance(0.2)
    log = v.BalanceLog()
    hidden = state.unbalance_angle is not None
    return (
        v.body(live),
        v.body(live, live.t - 0.5),
        v.free_body(live, ArrowScale(1.0), None, hidden),
        v.response(live, state.station, state.direction, state.top(), True),
        v.campbell(live, state.top(), True),
        v.balancing(log),
        v.strip(live),
        v.readout(live, hidden),
        v.element_names(system),
        v.element_boxes(system, state.element, hidden),
        v.rest_hz(system),
    )


def ready() -> Ready:
    from vib_tutorial.course import jeffcott_trials
    from vib_tutorial.course.jeffcott_trials import JeffcottTrial

    return Ready(
        "rotor_page",
        lambda: JeffcottTrial(),
        lambda setup: JeffcottTrial(**setup),
        _jeffcott_views,
        lambda: jeffcott_trials.TRIALS,
        lambda: jeffcott_trials.PROBLEMS,
        qt_free_notes=True,
    )
