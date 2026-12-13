"""fatigue_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from dataclasses import replace

from ready import Ready


def _fatigue_views(state):
    from vib_tutorial.view_models import fatigue as v

    run = v.live(state)
    early = (
        v.chain_drawing(run),
        v.trace(run),
        v.readout(run),
        v.rainflow_view(run),
        v.ranges_view(run),
        v.damage_view(run),
    )
    for _ in range(6):
        run.advance(1.0)
    views = (
        *early,
        v.chain_drawing(run),
        v.picture_at(run, run.t / 2),
        v.free_body(run),
        v.trace(run),
        v.readout(run),
        v.rainflow_view(run),
        v.ranges_view(run),
        v.damage_view(run),
    )
    v.configure(run, replace(state, payload=2 * state.payload, b=5.0))
    run.advance(1.0)
    return (*views, v.free_body(run), v.readout(run), v.damage_view(run))


def ready() -> Ready:
    from vib_tutorial.course import fatigue_trials
    from vib_tutorial.view_models.fatigue import FatigueState

    return Ready(
        "fatigue_page",
        lambda: FatigueState("", ""),
        lambda setup: FatigueState("", "", **setup),
        _fatigue_views,
        lambda: fatigue_trials.TRIALS,
        lambda: fatigue_trials.PROBLEMS,
        qt_free_notes=True,
    )
