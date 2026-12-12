"""variability_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _variability_views(state):
    import numpy as np

    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import variability as v

    s = v.resolve(state)
    system = state.chain() or ChainSystem.uniform(4)
    run = v.live(s)
    early = (v.ring_picture(run, 1.0, 0), v.blades_view(run), v.trace(run, 0))
    while run.t < 5.0:
        run.advance(1.0)
    blades = v.blades_view(run)
    f = v.frf_grid(system)
    _, mc = v.chains(system, v.scatter(s), 20, f)
    return (
        *early,
        v.ring_picture(run, 100.0, 1, at=run.t - 0.5),
        v.free_body(run, 1),
        v.trace(run, 1),
        blades,
        v.readout(run, blades),
        v.chains_view(system, v.scatter(s), f, mc),
        v.modes_view(run.ring, run.deltas, s.mode),
        v.forced_view(run.ring, np.asarray(run.deltas), s.engine_order),
    )


def ready() -> Ready:
    from vib_tutorial.course import variability_trials
    from vib_tutorial.view_models.variability import VariabilityState

    return Ready(
        "variability_page",
        lambda: VariabilityState("", ""),
        lambda setup: VariabilityState("", "", **setup),
        _variability_views,
        lambda: variability_trials.TRIALS,
        lambda: variability_trials.PROBLEMS,
        qt_free_notes=True,
    )
