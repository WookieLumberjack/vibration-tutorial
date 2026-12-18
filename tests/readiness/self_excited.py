"""self_excited_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _self_views(state):
    from vib_tutorial.view_models import live_self as ls
    from vib_tutorial.view_models import self_excited as v

    p = state.params()
    live = ls.LiveSelf(p)
    if p.body != ls.VIV:
        live.hold(p.rest + 0.02 * p.scale)
        live.let_go()
    live.advance(2.0)
    t, y = live.since_change()
    landed = v.Landed()
    col = ls.COL
    return (
        v.info(state),
        v.strip_label(state),
        v.speed_label(state),
        v.onset_view(state, landed.onsets),
        v.amplitude_view(state, landed.amplitudes),
        v.phase_view(
            state,
            y[:, col["x"]] - p.rest,
            y[:, col["v"]],
            v.last_cycle(y[:, col["v"]], y[:, col["fed"]], y[:, col["dissipated"]]),
        ),
        v.readout(state, live.t, False, True, live.stuck, None),
        v.drawn_forces(p, ls.free_body(live)),
        ls.energy_view(t, y),
    )


def ready() -> Ready:
    from vib_tutorial.course import self_excited_trials
    from vib_tutorial.view_models.self_excited import SelfTrial

    return Ready(
        "self_excited_page",
        lambda: SelfTrial("", ""),
        lambda setup: SelfTrial("", "", **setup),
        _self_views,
        lambda: self_excited_trials.TRIALS,
        lambda: self_excited_trials.PROBLEMS,
        qt_free_notes=True,
    )
