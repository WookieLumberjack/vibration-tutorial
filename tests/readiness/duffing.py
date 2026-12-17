"""duffing_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _duffing_views(state):
    from vib_tutorial.view_models import duffing as v
    from vib_tutorial.view_models import live_duffing as ld

    live = ld.LiveDuffing(state.params(), state.excitation())
    live.hold(0.03)
    live.let_go()
    live.advance(2.0)
    t, y = live.since_change()
    dwell = ld.Dwell()
    key = ld._key(live)
    return (
        v.info(state),
        v.span(state),
        v.response_view(state, dwell.current(key), dwell.earlier(key), live.cycles, ld.backbone(live), live.freq_hz),
        v.phase_view(y[:, ld.COL["x"]], y[:, ld.COL["v"]], v.section(live.cycles, 0.0), ld.harmonics(live)),
        v.chart_view(state, [], live.freq_hz),
        v.readout(state, live.t, live.freq_hz, live.sweeping, live.cycles, None, live.escaped, False),
        ld.free_body(live),
        ld.energy_view(t, y),
    )


def ready() -> Ready:
    from vib_tutorial.course import duffing_trials
    from vib_tutorial.view_models.duffing import DuffingTrial

    return Ready(
        "duffing_page",
        lambda: DuffingTrial("", ""),
        lambda setup: DuffingTrial("", "", **setup),
        _duffing_views,
        lambda: duffing_trials.TRIALS,
        lambda: duffing_trials.PROBLEMS,
        qt_free_notes=True,
    )
