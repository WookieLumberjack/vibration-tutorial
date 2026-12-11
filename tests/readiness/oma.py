"""oma_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from dataclasses import replace

from ready import Ready


def _oma_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import oma as v

    s = v.resolve(replace(state, duration=300.0, block=512), state.chain() or ChainSystem.uniform())
    run = v.live(s)
    empty = v.analyze(run)
    early = (v.chain_view(run, 0), v.spectrum_view(run, empty), v.modes_view(run, empty, None), v.efdd_view(empty, 1))
    while not run.done:
        run.advance(100.0)
    a = v.analyze(run)
    ssi = v.ssi_fit(run)
    return (
        *early,
        v.info(run),
        v.chain_view(run, 1, at=run.t - 1.0),
        v.free_body(run, 0),
        v.strip(run),
        v.spectrum_view(run, a),
        v.modes_view(run, a, ssi),
        v.efdd_view(a, 1),
        v.ssi_view(run, a, ssi),
        v.readout(run),
    )


def ready() -> Ready:
    from vib_tutorial.course import oma_trials
    from vib_tutorial.view_models.oma import OmaState

    return Ready(
        "oma_page",
        lambda: OmaState("", ""),
        lambda setup: OmaState("", "", **setup),
        _oma_views,
        lambda: oma_trials.TRIALS,
        lambda: oma_trials.PROBLEMS,
        qt_free_notes=True,
    )
