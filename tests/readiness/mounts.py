"""mounts_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _mounts_views(state):

    from vib_tutorial.view_models import mounts as v
    from vib_tutorial.view_models.live_mounts import LiveMounts

    live = LiveMounts(v.layout(state), v.drive(state))
    live.set_speed(state.rpm)
    live.advance(0.1)
    rpm, peaks = np.array([400.0, 500.0]), np.array([[5.0, 5.0, 5.0, 5.0, 20.0], [6.0, 6.0, 6.0, 6.0, 24.0]])
    return (
        v.modes_view(state, live.rpm),
        v.frequencies_view(state, [v.point(state)], True),
        v.frequencies_view(state, [], False),
        v.centre_view(state),
        v.force_view(state, rpm, peaks, True),
        v.free_body(live),
        v.readout(live),
    )


def ready() -> Ready:
    from vib_tutorial.course import mounts_trials
    from vib_tutorial.view_models.mounts import MountsTrial

    return Ready(
        "mounts_page",
        lambda: MountsTrial("", ""),
        lambda setup: MountsTrial("", "", **setup),
        _mounts_views,
        lambda: mounts_trials.TRIALS,
        lambda: mounts_trials.PROBLEMS,
        qt_free_notes=True,
    )
