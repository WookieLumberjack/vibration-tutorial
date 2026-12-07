"""sim_page's readiness entry (see `tests/test_readiness.py`)."""

from __future__ import annotations

import numpy as np
from ready import Ready


def _sim_views(state):

    from vib_tutorial.core import friction_zeta, modal_analysis, modal_coordinate_map
    from vib_tutorial.core.presets import without_absorber
    from vib_tutorial.view_models import damper_sweep
    from vib_tutorial.view_models import simulation as v

    system, force = v.setup(state)
    result = modal_analysis(system)
    method = v.Method.STATE_SPACE if state.state_space else v.Method.CLASSICAL
    entries = v.mode_entries(result, method)
    zf = friction_zeta(system, result, 0.02) if system.friction.any() else None
    frf = v.frf_view(system, result, force.target, force.base, without_absorber(system), 0.5)
    n, samples = system.n, 50
    x, vel = np.full((samples, n), 1e-3), np.zeros((samples, n))
    f, e, s_el, g = np.zeros(samples), np.zeros((samples, 6)), np.zeros((samples, 2 * n)), np.zeros((samples, 2))
    modal_map = modal_coordinate_map(system, result, complex_modes=state.state_space)
    rows = [v.plot_rows(coords, 0, modal_map, x, vel, f, e, s_el, g)(slice(None)) for coords in v.COORDS]
    ledger = (0.1, 0.0, 0.02, 0.0)
    swept = min(state.swept, n - 1)
    record = damper_sweep.land(damper_sweep.DamperRecord(swept), system, swept)
    return (
        damper_sweep.damping_view(record, system, swept, state.curves),
        damper_sweep.damping_view(record, system, swept, True),
        entries,
        v.table_view(result, method, zf),
        v.modal_note(system, result, method),
        frf,
        v.friction_view(frf.friction) if frf.friction is not None else None,
        [v.plot_curves(coords, 2, n, entries) for coords in v.COORDS],
        rows,
        v.energy_state(system, result, x[0], vel[0], 0.0, 0.0, ledger),
        v.store_stride(1e-3, 6.0, force),
        v.release_state(entries[0], state.amplitude),
        v.clock_text(1.5, 1e-3, None),
    )


def ready() -> Ready:
    from vib_tutorial.course import sim_trials
    from vib_tutorial.view_models.simulation import SimTrial

    return Ready(
        "sim_page",
        lambda: SimTrial("", ""),
        lambda setup: SimTrial("", "", **setup),
        _sim_views,
        lambda: sim_trials.TRIALS,
        lambda: sim_trials.PROBLEMS,
        qt_free_notes=True,
    )
