"""torsional_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _torsional_views(state):
    from vib_tutorial.view_models import torsional as v
    from vib_tutorial.view_models.live_train import LiveTrain

    train = state.drive_train()
    live = LiveTrain(train, state.drive_motor(), state.load, state.rpm)
    live.advance(1.0)
    link = min(state.element // 2, train.n - 2) if state.element % 2 == 0 else state.element // 2
    log = v.HolzerLog()
    log.walk(train, 40.0)
    top = state.top_rpm()
    rpm = np.linspace(top / 20, top, 20)
    return (
        v.drawing(live, v.TwistScale()),
        v.free_body(live, state.element // 2),
        v.criticals(live, link, top, True),
        v.response(live, link, rpm, v.steady_response(live.sim, rpm)),
        v.mode_shapes(train),
        v.holzer_view(train, log, 100.0, True),
        v.strip(live, link),
        v.readout(live, link),
        live.energy_view(),
        v.element_names(train),
        v.element_boxes(train, state.element),
        v.order_names(train),
    )


def ready() -> Ready:
    from vib_tutorial.course import torsional_trials
    from vib_tutorial.course.torsional_trials import TorsionalTrial

    return Ready(
        "torsional_page",
        lambda: TorsionalTrial(),
        lambda setup: TorsionalTrial(**setup),
        _torsional_views,
        lambda: torsional_trials.TRIALS,
        lambda: torsional_trials.PROBLEMS,
        qt_free_notes=True,
    )
