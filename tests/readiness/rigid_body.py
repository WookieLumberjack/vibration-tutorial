"""rigid_body_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _rigid_views(state):

    from vib_tutorial.core import rotation
    from vib_tutorial.core.rigid_body import compare
    from vib_tutorial.view_models import live_rigid_body as lrb
    from vib_tutorial.view_models import rigid_body as v

    body = v.body_of(state)
    live = lrb.LiveRigidBody(body)
    live.start(state.spin_axis, max(state.rate, 1.0), state.nudge, v.pose(state))
    live.kick(*v.kick_impulse(state.kick_axis, state.kick_size))
    live.advance(0.5)
    r = live.record
    w = lrb.start_rate(body, state.spin_axis, max(state.rate, 1.0), state.nudge)
    d = compare(body, w, rotation.quaternion(rotation.from_euler(*np.radians(v.pose(state)))), 1.0, 0.02)
    return (
        v.info(body),
        v.axes_view(body, np.eye(3)),
        v.components_note(0, v.Axes.SPACE, True),
        v.orientation_view(live.t, live.q, live.L, body),
        v.drift_note(d, 0.02),
        v.readout(live.t, live.omega(), live.L, live.kinetic()),
        lrb.energy_view(r.t[: r.size], r.y[: r.size]),
    )


def ready() -> Ready:
    from vib_tutorial.course import rigid_body_trials
    from vib_tutorial.view_models.rigid_body import RigidTrial

    return Ready(
        "rigid_body_page",
        lambda: RigidTrial("", ""),
        lambda setup: RigidTrial("", "", **setup),
        _rigid_views,
        lambda: rigid_body_trials.TRIALS,
        lambda: rigid_body_trials.PROBLEMS,
        qt_free_notes=True,
    )
