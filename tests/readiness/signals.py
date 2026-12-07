"""signals_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _signals_views(state):
    from vib_tutorial.view_models import signals as v

    run = v.live(state)
    run.hit()
    while run.blocks < 2:
        run.advance(0.5)
    return (
        v.info(state),
        v.acquisition_note(state),
        v.time_view(run, state),
        v.spectrum_view(run, state),
        v.free_body(run),
        v.readout(run, state),
        v.windows_view(state),
        v.spectrogram_view(run, state),
        v.sensor_view(state),
    )


def ready() -> Ready:
    from vib_tutorial.course import signals_trials
    from vib_tutorial.view_models.signals import SignalsState

    return Ready(
        "signals_page",
        lambda: SignalsState("", ""),
        lambda setup: SignalsState("", "", **setup),
        _signals_views,
        lambda: signals_trials.TRIALS,
        lambda: signals_trials.PROBLEMS,
        qt_free_notes=True,
    )
