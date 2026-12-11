"""test_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from dataclasses import replace

from ready import Ready


def _modal_test_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import modal_test as v

    s = v.resolve(replace(state, block=256, averages=2), state.chain() or ChainSystem.uniform())
    run = v.live(s)
    early = (v.chain_view(run), v.block_view(run, s), v.frf_view(run, s), v.modes_view(run, s))
    while not run.done:
        run.advance(50.0)
    modes = v.modes_view(run, s)
    return (
        *early,
        v.info(run),
        v.chain_view(run, at=1.0),
        v.free_body(run),
        v.strip(run, s),
        v.block_view(run, s),
        v.frf_view(run, s, modes),
        modes,
        v.readout(run),
    )


def ready() -> Ready:
    from vib_tutorial.course import modal_test_trials
    from vib_tutorial.view_models.modal_test import ModalTestState

    return Ready(
        "test_page",
        lambda: ModalTestState("", ""),
        lambda setup: ModalTestState("", "", **setup),
        _modal_test_views,
        lambda: modal_test_trials.TRIALS,
        lambda: modal_test_trials.PROBLEMS,
        qt_free_notes=True,
    )
