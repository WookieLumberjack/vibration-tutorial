"""sdof_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _sdof_views(state):

    from vib_tutorial.view_models import damping as laws
    from vib_tutorial.view_models import sdof as v
    from vib_tutorial.view_models.recorder import Point

    d = v.drive(state)
    measured = [Point(d.freq_hz, complex(1e-3, -5e-4), v.key(state))]  # a point the recorder landed
    t = np.linspace(0.0, 1.0, 400)
    x = 0.01 * np.sin(2 * np.pi * 3.0 * t)
    return (
        v.info(state),
        v.frf_view(state, measured, measured, True),
        v.frf_view(state, [], [], False),
        v.poles_view(v.viscous(state), state.model),
        laws.loop_view(state, t, x, np.gradient(x, t), 0.4 * np.cos(2 * np.pi * 3.0 * t), 1 / 3.0),
        laws.loss_view(state),
        laws.phasors(state, 0.3),
        laws.decay_readout(state, t, x, False),
    )


def ready() -> Ready:
    from vib_tutorial.course import sdof_trials
    from vib_tutorial.view_models.sdof import SdofTrial

    return Ready(
        "sdof_page",
        lambda: SdofTrial("", ""),
        lambda setup: SdofTrial("", "", **setup),
        _sdof_views,
        lambda: sdof_trials.TRIALS,
        lambda: sdof_trials.PROBLEMS,
        qt_free_notes=True,
    )
