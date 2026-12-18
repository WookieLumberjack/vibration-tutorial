"""frf_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _frf_views(state):
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.view_models import frf_forces as ff
    from vib_tutorial.view_models import frf_matrix as v

    system = state.system()
    data = v.frf_data(system, modal_analysis(system), state.expansion)
    sel = v.selected(data, state.unticked)
    return (
        data,
        v.mode_items(data),
        v.grid_view(data, state.quantity, sel, state.show_terms),
        v.detail_view(data, state.quantity, state.output, state.inputs, sel),
        v.detail_view(data, state.quantity, state.output, (0, 1), sel),
        ff.force_view(state, found := ff.identify(state, system)),
        ff.lcurve_view(found),
        ff.picard_view(state, found),
    )


def ready() -> Ready:
    from vib_tutorial.course import frf_trials
    from vib_tutorial.view_models.frf_matrix import FrfTrial

    return Ready(
        "frf_page",
        lambda: FrfTrial("", ""),
        lambda setup: FrfTrial("", "", **setup),
        _frf_views,
        lambda: frf_trials.TRIALS,
        lambda: frf_trials.PROBLEMS,
        qt_free_notes=True,
    )
