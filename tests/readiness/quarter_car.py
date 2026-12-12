"""quarter_car_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from dataclasses import replace

from ready import Ready


def _car_views(state):
    from vib_tutorial.view_models import quarter_car as v

    run = v.live(state)
    early = (v.car_picture(run, 1.0), v.trace(run), v.readout(run), v.psd_view(run, state.channel, True))
    for _ in range(12):
        run.advance(1.0)
    views = (
        *early,
        v.car_picture(run, 2.0),
        v.car_picture(run, 2.0, at=run.t / 2),
        v.free_body(run),
        v.trace(run),
        v.readout(run),
        v.psd_view(run, state.channel, state.theory),
        v.trade_view(state, run),
        v.half_view(state, run),
    )
    v.configure(run, replace(state, half=not state.half))
    run.advance(1.0)
    return (*views, v.car_picture(run, 2.0), v.free_body(run), v.half_view(state, run))


def ready() -> Ready:
    from vib_tutorial.course import quarter_car_trials
    from vib_tutorial.view_models.quarter_car import CarState

    return Ready(
        "quarter_car_page",
        lambda: CarState("", ""),
        lambda setup: CarState("", "", **setup),
        _car_views,
        lambda: quarter_car_trials.TRIALS,
        lambda: quarter_car_trials.PROBLEMS,
        qt_free_notes=True,
    )
