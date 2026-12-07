"""random_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from dataclasses import replace

from ready import Ready


def _random_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import random_vibration as v

    resolved = v.resolve(state, state.chain() or ChainSystem.uniform())
    run = v.live(replace(resolved, block=256))
    for _ in range(60):
        run.advance(1.0)
    return (
        v.info(run),
        v.analyzer_note(run),
        v.chain_view(run),
        v.time_view(run),
        v.rms_view(run),
        v.psd_view(run),
        v.input_view(run),
        v.statistics_view(run),
        v.miles_view(run),
        v.readout(run),
    )


def ready() -> Ready:
    from vib_tutorial.course import random_trials
    from vib_tutorial.view_models.random_vibration import RandomState

    return Ready(
        "random_page",
        lambda: RandomState("", ""),
        lambda setup: RandomState("", "", **setup),
        _random_views,
        lambda: random_trials.TRIALS,
        lambda: random_trials.PROBLEMS,
        qt_free_notes=True,
    )
