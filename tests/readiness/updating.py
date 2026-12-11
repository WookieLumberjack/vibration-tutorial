"""updating_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _updating_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import updating as v

    s = v.resolve(state, state.chain() or ChainSystem.uniform())
    run = v.live(s)
    early = (v.chain_views(run), v.readout(run), v.trace(run, 0), v.updating_view(run))
    while run.t < 30.0:
        run.advance(10.0)
    run.update_step()
    run.advance(5.0)
    return (
        *early,
        v.info(run),
        v.chain_views(run, at=run.t - 1.0),
        v.free_body(run, 0),
        v.trace(run, 1),
        v.readout(run),
        v.correlation_view(run),
        v.sensors_view(run),
        v.updating_view(run),
    )


def ready() -> Ready:
    from vib_tutorial.course import updating_trials
    from vib_tutorial.view_models.updating import UpdatingState

    return Ready(
        "updating_page",
        lambda: UpdatingState("", ""),
        lambda setup: UpdatingState("", "", **setup),
        _updating_views,
        lambda: updating_trials.TRIALS,
        lambda: updating_trials.PROBLEMS,
        qt_free_notes=True,
    )
