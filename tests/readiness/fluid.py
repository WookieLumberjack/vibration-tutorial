"""fluid_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _fluid_views(state):
    from vib_tutorial.view_models import fluid as v
    from vib_tutorial.view_models import live_fluid as lf

    live = lf.LiveFluid(state.params(), state.excitation())
    live.hold("body" if state.body != lf.TANK_HELD else "surface", 0.01)
    live.let_go()
    live.advance(2.0)
    t, y = live.since_change()
    landed = v.Landed()
    return (
        v.info(state),
        v.strip_label(state),
        v.added_view(state, landed.added),
        v.slosh_view(state, landed.slosh),
        v.damper_view(state, landed.dwell, lf._key(live)),
        v.readout(state, live.t, False, True, None),
        lf.free_body(live),
        lf.energy_view(t, y),
    )


def ready() -> Ready:
    from vib_tutorial.course import fluid_trials
    from vib_tutorial.view_models.fluid import FluidTrial

    return Ready(
        "fluid_page",
        lambda: FluidTrial("", ""),
        lambda setup: FluidTrial("", "", **setup),
        _fluid_views,
        lambda: fluid_trials.TRIALS,
        lambda: fluid_trials.PROBLEMS,
        qt_free_notes=True,
    )
