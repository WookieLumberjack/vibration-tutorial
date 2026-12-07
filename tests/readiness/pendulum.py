"""pendulum_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _pendulum_views(state):
    import math

    from vib_tutorial.view_models import live_pendulum as lp
    from vib_tutorial.view_models import pendulum as v

    p = v.pendulum(state)
    live = lp.LivePendulum(p)
    live.hold(math.radians(30.0))
    live.let_go()
    live.advance(3.0)
    t, y = live.since_change()
    rec = v.PeriodRecorder()
    rec.update(t, y[:, lp.COL["theta"]], live.changed_at, v.key(p))
    th = y[:, lp.COL["theta"]]
    return (
        v.info(p),
        v.free_body(p, live.theta, live.omega),
        v.free_body(p, 0.3, 0.0, held=True),
        v.period_view(p, rec.current(v.key(p)), rec.earlier(v.key(p)), True),
        v.period_view(p, [], [], False),
        v.phase_view(p, th, y[:, lp.COL["omega"]], v.phase_reach(p, float(np.abs(th).max()))),
        v.moment_view(p, live.theta, 1.0),
        lp.energy_view(t, y),
    )


def ready() -> Ready:
    from vib_tutorial.course import pendulum_trials
    from vib_tutorial.view_models.pendulum import PendulumTrial

    return Ready(
        "pendulum_page",
        lambda: PendulumTrial("", ""),
        lambda setup: PendulumTrial("", "", **setup),
        _pendulum_views,
        lambda: pendulum_trials.TRIALS,
        lambda: pendulum_trials.PROBLEMS,
        qt_free_notes=True,
    )
