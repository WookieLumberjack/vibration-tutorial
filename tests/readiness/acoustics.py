"""acoustics_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from dataclasses import replace

from ready import Ready


def _acoustics_views(state):
    from vib_tutorial.view_models import acoustics as v
    from vib_tutorial.view_models.live_acoustics import Kind, pace

    run = v.live(state)
    envelope = v.Envelope()
    early = (
        v.panel_drawing(run),
        v.slice_drawing(run),
        v.free_body(run),
        v.trace(run, envelope),
        v.readout(run),
        v.radiation_view(run),
        v.transmission_view(run),
        v.sea_view(run),
    )
    while not run.landed:
        run.advance(10 * pace(run.panel, run.drive))
        envelope.sample(run)
    field = run.slice_job()()
    views = (
        *early,
        v.panel_drawing(run),
        v.slice_drawing(run, field, run.landed_hz),
        v.free_body(run),
        v.trace(run, envelope),
        v.readout(run),
        v.radiation_view(run),
        v.transmission_view(run),
        v.sea_view(run),
    )
    v.configure(run, replace(state, kind=Kind.SOUND, angle=30.0, thickness=2 * state.thickness))
    run.advance(pace(run.panel, run.drive))
    return (*views, v.free_body(run), v.readout(run), v.transmission_view(run))


def ready() -> Ready:
    from vib_tutorial.course import acoustics_trials
    from vib_tutorial.view_models.acoustics import AcousticsState

    return Ready(
        "acoustics_page",
        lambda: AcousticsState("", ""),
        lambda setup: AcousticsState("", "", **setup),
        _acoustics_views,
        lambda: acoustics_trials.TRIALS,
        lambda: acoustics_trials.PROBLEMS,
        qt_free_notes=True,
    )
