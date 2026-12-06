"""#478's readiness checks (page standard item 9): what a page rebuilt to the standard must keep to, so a front end
other than Qt (a Rust UI, WebAssembly) could take it over. A page joins by adding its `Ready` entry to `READY`.

- **Its state, trials and problems are plain data:** its state type (its trial dataclass) survives a JSON round
  trip (`core/plain.py`), as do its trials and each practice problem's question over a few seeds, with its
  `setup` and `design` as the state they set up (the page's own `load_setup`'s). A problem's `make` and a spec's
  `goal` are code, found again by the problem's key.
- **Its view model returns plain data:** each panel's function, on the page's opening state and each trial,
  returns only numbers, strings, numeric arrays and dataclasses of them (`plain.impure`): no Qt, no pyqtgraph,
  colors as theme roles' names.
- **Its notes need no Qt** (`qt_free_notes`): `notes_pages.page_html` gathers them in a fresh interpreter without
  loading Qt (so they live in a Qt-free module, not the page's widget's). The glossary is the first; a page joins
  when its rebuild moves its notes out. The static export itself is `test_notes_export`'s.

Isolation and Duffing & Mathieu, the view-model pilots, joined first, as they were: neither's notes are Qt-free
yet, and Duffing's trials are presets, not its state (both are for their rebuilds). The Single oscillator, #478's
pilot, joined whole: its notes are `sdof_trials`'s (`links.NOTES_MODULES`); Damping models, the second, the same,
and Pendulums, Phase 4's first (`pendulum_trials`).
"""

from __future__ import annotations

import json
import subprocess
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import pytest

from vib_tutorial.core.plain import from_plain, impure, to_plain
from vib_tutorial.core.practice import Question

SEEDS = range(5)


@dataclass(frozen=True)
class Ready:
    page: str  # its attribute in links.COURSE
    state: Callable[[], Any]  # the page's opening state (as its Defaults puts it back)
    from_setup: Callable[[dict], Any]  # a problem's setup as the state it sets up (the page's load_setup's)
    views: Callable[[Any], Iterable[Any]]  # each panel's view of a state
    trials: Callable[[], tuple] = tuple  # its Things to try, as states
    problems: Callable[[], tuple] = tuple
    qt_free_notes: bool = False


def _isolation_views(state):
    import numpy as np

    from vib_tutorial.view_models import isolation as v
    from vib_tutorial.view_models import live_isolation as li
    from vib_tutorial.view_models.recorder import Point

    iso = v.isolator(state)
    measured = [Point(25.0, complex(0.09, -0.01), (v.key(state), li.MACHINE))]  # a point the dwell landed
    live = li.LiveIsolation(iso, state.shaking)
    live.advance(0.2)
    rpm, peaks = np.array([400.0, 500.0]), np.array([20.0, 60.0])
    return (
        v.mount_info(iso),
        v.t_view(state, measured, True),
        v.t_view(state, [], False),
        v.force_view(state, rpm, peaks, True),
        v.steady_note(iso, 0.0916, state.shaking),
        v.design_note(iso, 0.9),
        v.chart(iso),
        li.free_body(live),
    )


def _isolation() -> Ready:
    from vib_tutorial.course import isolation_trials
    from vib_tutorial.view_models.isolation import IsolationTrial

    return Ready(
        "isolation_page",
        lambda: IsolationTrial("", ""),
        lambda setup: IsolationTrial("", "", **setup),
        _isolation_views,
        lambda: isolation_trials.TRIALS,
        lambda: isolation_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _duffing_views(state):
    from vib_tutorial.core.duffing import Drive
    from vib_tutorial.view_models import duffing as v

    osc = state.oscillator()
    drive = Drive(state.freq_hz, state.start_hz, state.end_hz, state.sweep_time, state.mode)
    return (
        v.response(osc, v.x_range(drive)),
        v.chart_point(osc, state.freq_hz),
        v.osc_info(osc, None),
        v.branches(osc, state.freq_hz),
        v.steady_states(osc, state.freq_hz),
        v.drive_state(drive, 0.0),
    )


def _duffing() -> Ready:
    from vib_tutorial.view_models.duffing import DuffingSetup

    def problems():
        from vib_tutorial.gui.duffing import PROBLEMS

        return PROBLEMS

    return Ready("duffing_page", DuffingSetup, lambda setup: DuffingSetup(**setup), _duffing_views, tuple, problems)


def _sdof_views(state):
    import numpy as np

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


def _forcing_views(state):
    from vib_tutorial.view_models import forcing as v
    from vib_tutorial.view_models import live_forcing as lf

    osc = v.oscillator(state)
    live = lf.LiveForcing(osc)
    push = live.apply(v.pulse(state))
    live.advance(1.0)
    live.set_wave(v.forcing(state))
    live.advance(0.5)
    peak = lf.pulse_peak(live, push)
    return (
        v.info(osc),
        v.drive_note(live),
        v.conv_view(lf.convolution(live), osc),
        v.conv_view(None, osc),
        v.pulse_view([peak] if peak is not None else [], osc.zeta, True),
        v.harmonics_view(lf.harmonics(live, state.harmonics), osc, v.forcing(state), state.harmonics, True),
        v.harmonics_view(None, osc, v.forcing(state), state.harmonics, False),
    )


def _forcing() -> Ready:
    from vib_tutorial.course import forcing_trials
    from vib_tutorial.view_models.forcing import ForcingTrial

    return Ready(
        "forcing_page",
        lambda: ForcingTrial("", ""),
        lambda setup: ForcingTrial("", "", **setup),
        _forcing_views,
        lambda: forcing_trials.TRIALS,
        lambda: forcing_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _deriving_views(state):
    from vib_tutorial.view_models import deriving as v
    from vib_tutorial.view_models import live_disc_block as ldb
    from vib_tutorial.view_models import live_double_pendulum as ldp

    p, q = v.disc_block(state), v.double_pendulum(state)
    disc = ldb.LiveDiscBlock(p)
    disc.hold(0.02, -0.01)
    disc.let_go()
    disc.advance(0.5)
    swing = ldp.LiveDoublePendulum(q)
    swing.hold(0.4, 0.6)
    swing.let_go()
    swing.advance(0.5)
    rec, prec = disc.record, swing.record
    return (
        v.disc_info(p),
        v.pendulum_info(q),
        v.block_body(p, disc.z, disc.floor_force, disc.stuck),
        v.disc_body(p, disc.z, disc.floor_force, disc.stuck),
        v.bob_bodies(q, swing.z),
        v.disc_equations(p, state.coordinates),
        v.disc_two_ways(p),
        v.pendulum_equations(q, state.angles),
        v.pendulum_two_ways(q),
        v.contact_view(p, rec.t[: rec.size], rec.y[: rec.size]),
        v.pulls_view(q, prec.t[: prec.size], prec.y[: prec.size]),
        ldb.energy_view(rec.t[: rec.size], rec.y[: rec.size]),
        ldp.energy_view(prec.t[: prec.size], prec.y[: prec.size]),
    )


def _deriving() -> Ready:
    from vib_tutorial.course import deriving_trials
    from vib_tutorial.view_models.deriving import DerivingTrial

    return Ready(
        "deriving_page",
        lambda: DerivingTrial("", ""),
        lambda setup: DerivingTrial("", "", **setup),
        _deriving_views,
        lambda: deriving_trials.TRIALS,
        lambda: deriving_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _rigid_views(state):
    import numpy as np

    from vib_tutorial.core import rotation
    from vib_tutorial.core.rigid_body import compare
    from vib_tutorial.view_models import live_rigid_body as lrb
    from vib_tutorial.view_models import rigid_body as v

    body = v.body_of(state)
    live = lrb.LiveRigidBody(body)
    live.start(state.spin_axis, max(state.rate, 1.0), state.nudge, v.pose(state))
    live.kick(*v.kick_impulse(state.kick_axis, state.kick_size))
    live.advance(0.5)
    r = live.record
    w = lrb.start_rate(body, state.spin_axis, max(state.rate, 1.0), state.nudge)
    d = compare(body, w, rotation.quaternion(rotation.from_euler(*np.radians(v.pose(state)))), 1.0, 0.02)
    return (
        v.info(body),
        v.axes_view(body, np.eye(3)),
        v.components_note(0, v.Axes.SPACE, True),
        v.orientation_view(live.t, live.q, live.L, body),
        v.drift_note(d, 0.02),
        v.readout(live.t, live.omega(), live.L, live.kinetic()),
        lrb.energy_view(r.t[: r.size], r.y[: r.size]),
    )


def _rigid() -> Ready:
    from vib_tutorial.course import rigid_body_trials
    from vib_tutorial.view_models.rigid_body import RigidTrial

    return Ready(
        "rigid_body_page",
        lambda: RigidTrial("", ""),
        lambda setup: RigidTrial("", "", **setup),
        _rigid_views,
        lambda: rigid_body_trials.TRIALS,
        lambda: rigid_body_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _sdof() -> Ready:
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


def _pendulum_views(state):
    import math

    import numpy as np

    from vib_tutorial.view_models import live_pendulum as lp
    from vib_tutorial.view_models import pendulum as v

    p = v.pendulum(state)
    live = lp.LivePendulum(p)
    live.hold(math.radians(30.0))
    live.let_go()
    live.advance(3.0)
    t, y = live.since_change()
    rec = v.PeriodRecorder()
    rec.update(t, y[:, lp.COL["theta"]], live.changed_at, v.key(p))
    th = y[:, lp.COL["theta"]]
    return (
        v.info(p),
        v.free_body(p, live.theta, live.omega),
        v.free_body(p, 0.3, 0.0, held=True),
        v.period_view(p, rec.current(v.key(p)), rec.earlier(v.key(p)), True),
        v.period_view(p, [], [], False),
        v.phase_view(p, th, y[:, lp.COL["omega"]], v.phase_reach(p, float(np.abs(th).max()))),
        v.moment_view(p, live.theta, 1.0),
        lp.energy_view(t, y),
    )


def _pendulum() -> Ready:
    from vib_tutorial.course import pendulum_trials
    from vib_tutorial.view_models.pendulum import PendulumTrial

    return Ready(
        "pendulum_page",
        lambda: PendulumTrial("", ""),
        lambda setup: PendulumTrial("", "", **setup),
        _pendulum_views,
        lambda: pendulum_trials.TRIALS,
        lambda: pendulum_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _bases_views(state):
    import numpy as np

    from vib_tutorial.view_models import bases as v
    from vib_tutorial.view_models import live_bases as lb

    s, V = v.system(state), v.basis(state)
    live = lb.LiveBases(s)
    live.hold(np.array([0.04, -0.01]))
    live.let_go()
    live.advance(1.0)
    t, y = live.since_change()
    x, xd = y[:, lb.COL["x1"] : lb.COL["x2"] + 1], y[:, lb.COL["v1"] : lb.COL["v2"] + 1]
    rec = v.RailRecorder()
    rec.update(30.0, 3.3, v.key(s), 1.0)
    return (
        v.plane_view(s, V, state.rail, True),
        v.projection(V, False, x[-1]),
        v.matrices_view(s, V, state.rail),
        v.shares(s, V, state.rail, x, xd),
        v.energy_sum(v.shares(s, V, state.rail, x, xd)),
        v.energy_triangles(s, V, state.rail, x, xd),
        v.rail_view(s, rec.current(v.key(s)), rec.earlier(v.key(s)), True, 30.0),
        lb.energy_view(t, y),
    )


def _bases() -> Ready:
    from vib_tutorial.course import bases_trials
    from vib_tutorial.view_models.bases import BasesTrial

    return Ready(
        "bases_page",
        lambda: BasesTrial("", ""),
        lambda setup: BasesTrial("", "", **setup),
        _bases_views,
        lambda: bases_trials.TRIALS,
        lambda: bases_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _state_views(state):
    import numpy as np

    from vib_tutorial.view_models import live_bases as lb
    from vib_tutorial.view_models import state_space as v

    s = v.system(state)
    live = lb.LiveBases(s)
    x0, v0 = v.start_state(s, 1)
    live.hold_state(x0, v0)
    live.let_go()
    live.advance(1.0)
    _, y = live.since_change()
    x, xd = y[:, lb.COL["x1"] : lb.COL["x2"] + 1], y[:, lb.COL["v1"] : lb.COL["v2"] + 1]
    own = v.own_of(state)
    T = v.basis_of(s, state.basis, own)
    return (
        v.labels(s, state.basis),
        v.pairs(T, x, xd),
        v.place(T, np.zeros(4), 0, 1.0, 2.0),
        v.x_plane(s),
        v.matrices_view(s, state.basis, own, None, state.written),
        v.matrices_view(s, state.basis, own, None, v.COMPLEX),
        v.sizes(s, x, xd),
        v.pair_shapes(s, state.basis, own, state.written),
        lb.energy_view(*live.since_change()),
    )


def _state() -> Ready:
    from vib_tutorial.course import state_space_trials
    from vib_tutorial.view_models.state_space import StateTrial

    return Ready(
        "state_page",
        lambda: StateTrial("", ""),
        lambda setup: StateTrial("", "", **setup),
        _state_views,
        lambda: state_space_trials.TRIALS,
        lambda: state_space_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _sim_views(state):
    import numpy as np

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


def _sim() -> Ready:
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


def _frf_views(state):
    from vib_tutorial.core import modal_analysis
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
    )


def _frf() -> Ready:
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


def _coupling() -> Ready:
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


def _cms() -> Ready:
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


def _mounts_views(state):
    import numpy as np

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


def _mounts() -> Ready:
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


def _integration_views(state):
    from vib_tutorial.view_models import integration as v

    live = v.live(state)
    recorder = v.SpectralRecorder()
    for _ in range(60):
        live.advance(1 / 60)
        recorder.take(live)
    return (
        v.info(live.model),
        v.step_text(live.model, live.h),
        v.body_view(live),
        v.time_view(live),
        v.error_view(live),
        v.scheme_rows(live),
        v.limit_text(live.schemes),
        *(v.spectral_view(tab, live, recorder, theory) for tab in range(3) for theory in (False, True)),
    )


def _integration() -> Ready:
    from vib_tutorial.course import integration_trials
    from vib_tutorial.view_models.integration import IntegrationTrial

    return Ready(
        "integration_page",
        lambda: IntegrationTrial("", ""),
        lambda setup: IntegrationTrial("", "", **setup),
        _integration_views,
        lambda: integration_trials.TRIALS,
        lambda: integration_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _continuum_views(state):
    from vib_tutorial.view_models import continuum as v

    run = v.live(state)
    for _ in range(20):
        run.advance(0.002)
    bodies = (v.plate_view(run),) if state.plate else (v.body_view(run),)
    return (
        v.info(state),
        v.mesh_text(state),
        *bodies,
        v.dispersion_view(state, run, False),
        v.dispersion_view(state, run, True),
        v.error_view(state),
        v.density_view(state),
    )


def _continuum() -> Ready:
    from vib_tutorial.course import continuum_trials
    from vib_tutorial.view_models.continuum import ContinuumState

    return Ready(
        "continuum_page",
        lambda: ContinuumState("", ""),
        lambda setup: ContinuumState("", "", **setup),
        _continuum_views,
        lambda: continuum_trials.TRIALS,
        lambda: continuum_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _frame_views(state):
    from vib_tutorial.view_models import frame_builder as v

    run = v.live(state)
    if run.model is not None:
        run.advance(20 * run.step_size())
    display = v.Display()
    return (
        v.summary(state),
        v.mode_rows(state),
        v.canvas_view(state, run, display),
        v.assembly_view(state),
        v.response_view(state, run),
        v.formulations_view(state),
    )


def _frame() -> Ready:
    from vib_tutorial.course import frame_builder_trials
    from vib_tutorial.view_models.frame_builder import FrameState

    return Ready(
        "frame_page",
        lambda: FrameState("", ""),
        lambda setup: FrameState("", "", **setup),
        _frame_views,
        lambda: frame_builder_trials.TRIALS,
        lambda: frame_builder_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _signals_views(state):
    from vib_tutorial.view_models import signals as v

    run = v.live(state)
    run.hit()
    while run.blocks < 2:
        run.advance(0.5)
    return (
        v.info(state),
        v.acquisition_note(state),
        v.time_view(run, state),
        v.spectrum_view(run, state),
        v.free_body(run),
        v.readout(run, state),
        v.windows_view(state),
        v.spectrogram_view(run, state),
        v.sensor_view(state),
    )


def _signals() -> Ready:
    from vib_tutorial.course import signals_trials
    from vib_tutorial.view_models.signals import SignalsState

    return Ready(
        "signals_page",
        lambda: SignalsState("", ""),
        lambda setup: SignalsState("", "", **setup),
        _signals_views,
        lambda: signals_trials.TRIALS,
        lambda: signals_trials.PROBLEMS,
        qt_free_notes=True,
    )


def _random_views(state):
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import random_vibration as v

    resolved = v.resolve(state, state.system() or ChainSystem.uniform())
    run = v.live(replace(resolved, block=256))
    for _ in range(60):
        run.advance(1.0)
    return (
        v.info(run),
        v.analyzer_note(run),
        v.chain_view(run),
        v.time_view(run),
        v.rms_view(run),
        v.psd_view(run),
        v.input_view(run),
        v.statistics_view(run),
        v.miles_view(run),
        v.readout(run),
    )


def _random() -> Ready:
    from vib_tutorial.course import random_trials
    from vib_tutorial.view_models.random_vibration import RandomState

    return Ready(
        "random_page",
        lambda: RandomState("", ""),
        lambda setup: RandomState("", "", **setup),
        _random_views,
        lambda: random_trials.TRIALS,
        lambda: random_trials.PROBLEMS,
        qt_free_notes=True,
    )


READY = {
    r.page: r
    for r in (
        _isolation(),
        _forcing(),
        _duffing(),
        _sdof(),
        _pendulum(),
        _deriving(),
        _bases(),
        _state(),
        _rigid(),
        _sim(),
        _frf(),
        _coupling(),
        _cms(),
        _mounts(),
        _integration(),
        _continuum(),
        _frame(),
        _signals(),
        _random(),
    )
}
QT_FREE_NOTES = ["glossary", *(name for name, r in READY.items() if r.qt_free_notes)]


def _through_json(obj: Any) -> Any:
    return from_plain(type(obj), json.loads(json.dumps(to_plain(obj))))


def _states(ready: Ready) -> list:
    return [ready.state(), *ready.trials()]


@pytest.mark.parametrize("page", READY)
def test_a_ready_pages_state_and_trials_survive_json(page):
    for state in _states(READY[page]):
        assert _through_json(state) == state, getattr(state, "name", state)


@pytest.mark.parametrize("page", READY)
def test_a_ready_pages_problems_survive_json(page):
    ready = READY[page]
    problems = ready.problems()
    assert problems, f"{page} has no practice problems to check"
    for problem in problems:
        for seed in SEEDS:
            q = problem.make(np.random.default_rng(seed))
            data = replace(q, goal=None, setup=None, design=None)  # the goal is code; the setups are states
            assert from_plain(Question, json.loads(json.dumps(to_plain(data)))) == data, problem.key
            for setup in (q.setup, q.design):
                if setup is not None:
                    state = ready.from_setup(setup)
                    assert _through_json(state) == state, problem.key


@pytest.mark.parametrize("page", READY)
def test_a_ready_pages_view_model_returns_plain_data(page):
    ready = READY[page]
    for state in _states(ready):
        for view in ready.views(state):
            assert impure(view) == [], (page, getattr(state, "name", ""), type(view).__name__)


@pytest.mark.parametrize("page", QT_FREE_NOTES)
def test_a_ready_pages_notes_gather_without_qt(page):
    code = (
        "import sys\n"
        "from vib_tutorial.course.notes_pages import page_html\n"
        f"assert page_html({page!r})\n"
        "print(sorted({m.split('.')[0] for m in sys.modules} & {'PySide6', 'shiboken6', 'pyqtgraph'}))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]", f"{page}'s notes load Qt: they belong in a Qt-free module"
