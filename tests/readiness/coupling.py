"""coupling_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _coupling_views(state):
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.view_models import coupling as v

    c = v.couple(state, modal_analysis(state.system()))
    model = c.model
    return (
        v.mode_choices(c),
        v.subsystem_rows(c),
        v.oscillator_rows(model) if model is not None else (),
        v.result_rows(c.comparisons),
        v.summary(c),
        v.result_note(c),
        v.schematic_view(c),
        v.veering_view(c, state.sweep),
        v.shapes_view(c),
        v.frf_view(c, state.frf_point),
    )


def ready() -> Ready:
    from vib_tutorial.course import coupling_trials
    from vib_tutorial.view_models.coupling import CouplingTrial

    return Ready(
        "coupling_page",
        lambda: CouplingTrial("", ""),
        lambda setup: CouplingTrial("", "", **setup),
        _coupling_views,
        lambda: coupling_trials.TRIALS,
        lambda: coupling_trials.PROBLEMS,
        qt_free_notes=True,
    )
