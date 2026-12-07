"""state_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _state_views(state):

    from vib_tutorial.view_models import live_bases as lb
    from vib_tutorial.view_models import state_space as v

    s = v.system(state)
    live = lb.LiveBases(s)
    x0, v0 = v.start_state(s, 1)
    live.hold_state(x0, v0)
    live.let_go()
    live.advance(1.0)
    _, y = live.since_change()
    x, xd = y[:, lb.COL["x1"] : lb.COL["x2"] + 1], y[:, lb.COL["v1"] : lb.COL["v2"] + 1]
    own = v.own_of(state)
    T = v.basis_of(s, state.basis, own)
    return (
        v.labels(s, state.basis),
        v.pairs(T, x, xd),
        v.place(T, np.zeros(4), 0, 1.0, 2.0),
        v.x_plane(s),
        v.matrices_view(s, state.basis, own, None, state.written),
        v.matrices_view(s, state.basis, own, None, v.COMPLEX),
        v.sizes(s, x, xd),
        v.pair_shapes(s, state.basis, own, state.written),
        lb.energy_view(*live.since_change()),
    )


def ready() -> Ready:
    from vib_tutorial.course import state_space_trials
    from vib_tutorial.view_models.state_space import StateTrial

    return Ready(
        "state_page",
        lambda: StateTrial("", ""),
        lambda setup: StateTrial("", "", **setup),
        _state_views,
        lambda: state_space_trials.TRIALS,
        lambda: state_space_trials.PROBLEMS,
        qt_free_notes=True,
    )
