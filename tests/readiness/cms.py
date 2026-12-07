"""cms_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

from ready import Ready


def _cms_views(state):
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.view_models import cms as v

    c = v.reduce(state, modal_analysis(state.system()))
    methods = v.methods(c)
    return (
        v.method_text(state.method),
        v.kept_rows(c),
        v.summary(c),
        v.comparison_headers(state.method),
        v.comparison_rows(c),
        v.component_rows(c),
        v.component_note(c),
        v.schematic_view(c),
        v.shape_view(c, 0, 0),
        v.frf_view(c),
        v.basis_view(c),
        v.methods_rows(methods),
        v.methods_header(methods),
        v.convergence_view(methods, 0),
    )


def ready() -> Ready:
    from vib_tutorial.course import cms_trials
    from vib_tutorial.view_models.cms import CmsTrial

    return Ready(
        "cms_page",
        lambda: CmsTrial("", ""),
        lambda setup: CmsTrial("", "", **setup),
        _cms_views,
        lambda: cms_trials.TRIALS,
        lambda: cms_trials.PROBLEMS,
        qt_free_notes=True,
    )
