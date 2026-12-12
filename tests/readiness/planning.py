"""planning_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _planning_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import planning as v

    system = state.chain() or ChainSystem.uniform()
    s = v.resolve(state, system)
    p = v.plan(s, system)
    run = v.live(s, system, p)
    early = (v.chain_picture(run), v.ods_view(run, p), v.trace(run, 0))
    while run.t < 20.0:
        run.advance(5.0)
    ods = v.ods_view(run, p)
    return (
        *early,
        v.info(p),
        v.chain_picture(run, at=run.t - 1.0),
        v.free_body(run, 0),
        v.trace(run, 1),
        ods,
        v.readout(run, ods),
        v.placement_view(p),
        v.spectrum_curves(run, p),
        v.spectrum_dots(run),
        v.parts_view(run),
    )


def ready() -> Ready:
    from vib_tutorial.course import planning_trials
    from vib_tutorial.view_models.planning import PlanningState

    return Ready(
        "planning_page",
        lambda: PlanningState("", ""),
        lambda setup: PlanningState("", "", **setup),
        _planning_views,
        lambda: planning_trials.TRIALS,
        lambda: planning_trials.PROBLEMS,
        qt_free_notes=True,
    )
