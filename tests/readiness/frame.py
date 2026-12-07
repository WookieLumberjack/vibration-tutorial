"""frame_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _frame_views(state):
    from vib_tutorial.view_models import frame_builder as v

    run = v.live(state)
    if run.model is not None:
        run.advance(20 * run.step_size())
    display = v.Display()
    return (
        v.summary(state),
        v.mode_rows(state),
        v.canvas_view(state, run, display),
        v.assembly_view(state),
        v.response_view(state, run),
        v.formulations_view(state),
    )


def ready() -> Ready:
    from vib_tutorial.course import frame_builder_trials
    from vib_tutorial.view_models.frame_builder import FrameState

    return Ready(
        "frame_page",
        lambda: FrameState("", ""),
        lambda setup: FrameState("", "", **setup),
        _frame_views,
        lambda: frame_builder_trials.TRIALS,
        lambda: frame_builder_trials.PROBLEMS,
        qt_free_notes=True,
    )
