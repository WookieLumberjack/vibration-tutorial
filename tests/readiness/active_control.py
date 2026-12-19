"""active_control_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _control_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import active_control as v
    from vib_tutorial.view_models import recorder as rec
    from vib_tutorial.view_models.live_control import damping_point, ring_ready

    system = state.chain() or ChainSystem.uniform()
    s = v.resolve(state, system)
    run = v.live(s, system)
    early = (v.chain_picture(run), v.trace(run, s.out), v.readout(run))
    landed = v.Landed()
    if s.kind == v.TAP:
        run.tap()
    while run.t < 8.0:
        run.advance(2.0)
        if ring_ready(run) and (point := damping_point(run)) is not None:
            landed.land(point)
    return (
        *early,
        v.info(run),
        v.chain_picture(run, at=run.t - 1.0),
        v.free_body(run),
        v.trace(run, s.out),
        v.damping_view(run, landed),
        v.locus_view(run, (s.gain,), True),
        v.response_view(run, rec.Recorder(), s.out),
        v.readout(run),
    )


def ready() -> Ready:
    from vib_tutorial.course import active_control_trials
    from vib_tutorial.view_models.active_control import ControlState

    return Ready(
        "active_control_page",
        lambda: ControlState("", ""),
        lambda setup: ControlState("", "", **setup),
        _control_views,
        lambda: active_control_trials.TRIALS,
        lambda: active_control_trials.PROBLEMS,
        qt_free_notes=True,
    )
