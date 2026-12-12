"""shock_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _shock_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import shock as v

    chain = ChainSystem.uniform(4)
    s = v.resolve(state, chain)
    run = v.live(s, chain)
    early = (v.table_picture(run, s.picked), v.trace(run, s.picked), v.dots(run, s.picked), v.readout(run, 0))
    v.fire(run, s)
    while run.t < 2.0:
        run.advance(1.0)
    return (
        *early,
        v.table_picture(run, s.picked),
        v.table_picture(run, 0, at=run.t / 2),
        v.free_body(run, s.picked),
        v.trace(run, s.picked),
        v.dots(run, s.picked),
        v.readout(run, s.picked),
        v.spectrum_view(run),
        v.building_view(run, s.rule),
        v.design_view(s, chain),
    )


def ready() -> Ready:
    from vib_tutorial.course import shock_trials
    from vib_tutorial.view_models.shock import ShockState

    return Ready(
        "shock_page",
        lambda: ShockState("", ""),
        lambda setup: ShockState("", "", **setup),
        _shock_views,
        lambda: shock_trials.TRIALS,
        lambda: shock_trials.PROBLEMS,
        qt_free_notes=True,
    )
