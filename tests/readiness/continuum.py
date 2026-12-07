"""continuum_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _continuum_views(state):
    from vib_tutorial.view_models import continuum as v

    run = v.live(state)
    for _ in range(20):
        run.advance(0.002)
    bodies = (v.plate_view(run),) if state.plate else (v.body_view(run),)
    return (
        v.info(state),
        v.mesh_text(state),
        *bodies,
        v.dispersion_view(state, run, False),
        v.dispersion_view(state, run, True),
        v.error_view(state),
        v.density_view(state),
    )


def ready() -> Ready:
    from vib_tutorial.course import continuum_trials
    from vib_tutorial.view_models.continuum import ContinuumState

    return Ready(
        "continuum_page",
        lambda: ContinuumState("", ""),
        lambda setup: ContinuumState("", "", **setup),
        _continuum_views,
        lambda: continuum_trials.TRIALS,
        lambda: continuum_trials.PROBLEMS,
        qt_free_notes=True,
    )
