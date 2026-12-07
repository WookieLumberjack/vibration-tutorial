"""integration_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _integration_views(state):
    from vib_tutorial.view_models import integration as v

    live = v.live(state)
    recorder = v.SpectralRecorder()
    for _ in range(60):
        live.advance(1 / 60)
        recorder.take(live)
    return (
        v.info(live.model),
        v.step_text(live.model, live.h),
        v.body_view(live),
        v.time_view(live),
        v.error_view(live),
        v.scheme_rows(live),
        v.limit_text(live.schemes),
        *(v.spectral_view(tab, live, recorder, theory) for tab in range(3) for theory in (False, True)),
    )


def ready() -> Ready:
    from vib_tutorial.course import integration_trials
    from vib_tutorial.view_models.integration import IntegrationTrial

    return Ready(
        "integration_page",
        lambda: IntegrationTrial("", ""),
        lambda setup: IntegrationTrial("", "", **setup),
        _integration_views,
        lambda: integration_trials.TRIALS,
        lambda: integration_trials.PROBLEMS,
        qt_free_notes=True,
    )
