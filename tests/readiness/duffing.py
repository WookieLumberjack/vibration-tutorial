"""duffing_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _duffing_views(state):
    from vib_tutorial.core.duffing import Drive
    from vib_tutorial.view_models import duffing as v

    osc = state.oscillator()
    drive = Drive(state.freq_hz, state.start_hz, state.end_hz, state.sweep_time, state.mode)
    return (
        v.response(osc, v.x_range(drive)),
        v.chart_point(osc, state.freq_hz),
        v.osc_info(osc, None),
        v.branches(osc, state.freq_hz),
        v.steady_states(osc, state.freq_hz),
        v.drive_state(drive, 0.0),
    )


def ready() -> Ready:
    from vib_tutorial.view_models.duffing import DuffingSetup

    def problems():
        from vib_tutorial.gui.duffing import PROBLEMS

        return PROBLEMS

    return Ready("duffing_page", DuffingSetup, lambda setup: DuffingSetup(**setup), _duffing_views, tuple, problems)
