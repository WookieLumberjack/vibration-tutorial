"""stability_page's readiness entry (Rotor stability, rebuilt; see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _stability_views(state):
    from vib_tutorial.course.stability_trials import TRIP
    from vib_tutorial.view_models import jeffcott as body
    from vib_tutorial.view_models import stability as v
    from vib_tutorial.view_models.free_body import ArrowScale
    from vib_tutorial.view_models.live_rotor import LiveRotor

    system = state.system()
    live = LiveRotor(system, 0.0)
    live.trip = TRIP
    live.watch_spectra()
    live.set_speed(state.running_rpm())
    live.advance(1.0)
    live.tap()
    live.advance(1.1)
    return (
        body.body(live),
        body.free_body(live, ArrowScale(1.0)),
        body.strip(live),
        v.stability(live, state.top(), True),
        v.waterfall(live, state.top(), state.log),
        v.readout(live),
        v.element_names(system),
        v.element_boxes(system, min(state.element, len(v.element_names(system)) - 1)),
    )


def ready() -> Ready:
    from vib_tutorial.course import stability_trials
    from vib_tutorial.course.stability_trials import StabilityTrial

    return Ready(
        "stability_page",
        lambda: StabilityTrial(),
        lambda setup: StabilityTrial(**setup),
        _stability_views,
        lambda: stability_trials.TRIALS,
        lambda: stability_trials.PROBLEMS,
        qt_free_notes=True,
    )
