"""gyroscope_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _gyroscope_views(state):
    from vib_tutorial.view_models import gyroscope as v
    from vib_tutorial.view_models.live_top import AXIS, COL, MOMENTUM, LiveTop

    live = LiveTop(state.motion, state.round_top)
    live.advance(1.0)
    log = v.PrecessionLog()
    log.offer(live, state.top.polar)
    row = live.last()
    views = [
        v.path_view(live),
        v.free_body(live),
        live.energy_view(),
        v.readout(live),
        v.launch_info(state.motion, state.launch),
    ]
    table = state.round_top
    if table is None:
        views += [
            v.info(state.top),
            v.potential_view(state.top, row[MOMENTUM], row[AXIS], float(row[COL["energy"]])),
            v.precession_view(state.top, state.tilt, log.points, 3000.0),
            v.push_torque(state.top.mass, 0.1, row[AXIS] * 0.1, np.array([0.0, 0.01, 0.0])),
        ]
    else:
        views += [
            v.table_info(table),
            v.table_potential_view(table, float(row[COL["jellett"]]), row[AXIS], float(row[COL["energy"]])),
        ]
    return tuple(views)


def ready() -> Ready:
    from vib_tutorial.course import gyroscope_trials
    from vib_tutorial.course.gyroscope_trials import GyroTrial

    return Ready(
        "gyroscope_page",
        lambda: GyroTrial("", ""),
        lambda setup: GyroTrial("", "", **setup),
        _gyroscope_views,
        lambda: gyroscope_trials.TRIALS,
        lambda: gyroscope_trials.PROBLEMS,
        qt_free_notes=True,
    )
