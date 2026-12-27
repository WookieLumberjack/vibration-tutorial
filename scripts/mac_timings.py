"""Frame timings on this machine's own display, scenario by scenario, as a report to paste into #316.

    uv run python scripts/mac_timings.py                    # every scenario, ~3 minutes
    uv run python scripts/mac_timings.py --seconds 4 rotor  # just the scenarios whose label has "rotor"
    uv run python scripts/mac_timings.py rub                # the partial and full rubs on Rotor stability
    uv run python scripts/mac_timings.py "single oscillator" # the live mass, under each damping law
    uv run python scripts/mac_timings.py --app "dist/Vibration Tutorial.app/Contents/MacOS/vib-tutorial"

It opens the window on the real display (not offscreen: the point is the display's own painting, which
on a Retina Mac is most of a frame), runs each scenario through the pages' own controls, and logs every
frame (`VIB_FRAME_STATS`) to <out>/frames.csv. Each scenario gets a second to settle, then `--seconds` of
frames are counted. <out>/report.md has a line per scenario: frames per second, the computing (work) and
drawing (paint) per frame, median and 95th percentile, how many frames were late, and how fast the
simulation ran against what was asked. Under it, *Where the paint goes* splits each scenario's paint by
plot: the milliseconds a frame each plot took to repaint (its items, held pixmaps and the raster at the
display's scale), the most costly first, and the rest of the window (controls, labels, the 3D views) as
"other". The rotor page's opening is timed too, and with `--app` the packaged app's start-up, cold then
warm, as the release workflow measures it.

Each scenario's legend placements are timed too (*Legend placement*: they run on their own timer between
frames, so they show in neither column). *Held curves* counts how often a held curve (`plot_patches.hold_still`)
was stroked again a frame, and the ms that took: about 0 when its pixmap is kept, one a frame when Qt's pixmap
cache drops it (#409 N-2). The Single oscillator runs a second time with its curves not held, to show what holding
gains on this display.

Leave the window alone while it runs: a click or a key press is logged as an input but changes the run.
`scripts/frame_report.py <out>/frames.csv` cuts the same log by what was on screen instead. To share a
run, paste <out>/report.md into the issue as it is (the CSV only if asked: it's large).
"""

from __future__ import annotations

import argparse
import importlib
import json
import math
import os
import platform
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from vib_tutorial import ONE_THREAD

# BLAS on one thread, as the app runs it (vib_tutorial.main), set before NumPy loads: on OpenBLAS's pool the
# cracked shaft's waterfall blocks took 1.2 s each, not 15 ms, which the app never sees.
os.environ.update({name: os.environ.get(name, "1") for name in ONE_THREAD})

import numpy as np

MARK = "mac_timings: "  # the input rows that start and end a scenario in the log
SETTLE_S = 1.0


@dataclass
class Scenario:
    label: str
    note: str  # what it measures (which #130 or #83 item)
    setup: Callable  # (window) -> (page, asked speed × real time), started and showing
    seconds: float | None = None  # its own length, where shorter than --seconds (a start-up that ends)


def _sim(w, **trial):
    from vib_tutorial.course.sim_trials import SimTrial

    w.pages.setCurrentWidget(w.sim_page)
    w.sim_page.apply_trial(SimTrial("timing", "", **trial))
    return w.sim_page, w.sim_page.controls.speed_factor


def _stiff(friction: float):
    def setup(w):
        return _sim(
            w,
            masses=(1.0,) * 8,
            springs=(1e8,) * 8,
            dampers=(0.5,) * 8,
            friction=friction,
            freq_hz=50.0,
            force=100.0,
            apply=True,
        )

    return setup


def _sim_trial(w):
    from vib_tutorial.course.sim_trials import TRIALS

    w.pages.setCurrentWidget(w.sim_page)
    w.sim_page.apply_trial(TRIALS[0])
    return w.sim_page, w.sim_page.controls.speed_factor


def _duffing(trial: str, speed: float):
    def setup(w):
        from vib_tutorial.gui import duffing

        page = w.duffing_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        page.speed.setCurrentIndex(duffing.SPEEDS.index(speed))
        return page, speed

    return setup


def _fluid(trial: str, speed: float):
    def setup(w):
        from vib_tutorial.gui import fluid_structure

        page = w.fluid_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        page.speed.setCurrentIndex(fluid_structure.SPEEDS.index(speed))
        return page, speed

    return setup


def _self_excited(trial: str, speed: float):
    def setup(w):
        from vib_tutorial.gui import self_excited

        page = w.self_excited_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        page.speed.setCurrentIndex(self_excited.SPEEDS.index(speed))
        return page, speed

    return setup


def _jeffcott(trial: str, tab: int | None = None):
    def setup(w):
        from vib_tutorial.gui import jeffcott

        page = w.rotor_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        if tab is not None:
            page.tabs.setCurrentIndex(tab)
        if not page.running:
            page.run_button.click()
        return page, jeffcott.PLAYBACK[page.speed.currentIndex()]

    return setup


def _stability(trial: str, tab: int | None = None):
    def setup(w):
        from vib_tutorial.gui import stability

        page = w.stability_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        if tab is not None:
            page.tabs.setCurrentIndex(tab)
        if not page.running:
            page.run_button.click()
        return page, stability.PLAYBACK[page.speed.currentIndex()]

    return setup


def _bearings(trial: str):
    def setup(w):
        from vib_tutorial.gui import bearings

        page = w.bearings_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        if not page.running:
            page.run_button.click()
        return page, bearings.PLAYBACK[page.speed.currentIndex()]

    return setup


def _torsional(trial: str):
    def setup(w):
        from vib_tutorial.gui import torsional

        page = w.torsional_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        if not page.running:
            page.run_button.click()
        return page, torsional.PLAYBACK[page.speed.currentIndex()]

    return setup


def _live_sdof(trial: str):
    """The Single oscillator's trial `trial`, live (its frame loop steps the mass), at 1×."""

    def setup(w):
        from vib_tutorial.gui import sdof

        page = w.sdof_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(sdof.TRIALS) if t.name.startswith(trial)))
        return page, 1.0

    return setup


def _live_continuum(trial: str):
    """Continuous systems' trial `trial`, live (the continuum and its mesh, or the plate), at 1×."""

    def setup(w):
        from vib_tutorial.gui import continuum

        page = w.continuum_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(continuum.TRIALS) if t.name.startswith(trial)))
        return page, 1.0

    return setup


SCENARIO_TIMER = "scenario"  # the object name of a timer a scenario drives the page by, stopped with it


def stop(w, page) -> None:
    """Stop the scenario's motion, whichever kind the page has, and any timer it drove the page by: one left
    running works on, hidden, through every later scenario, in time between frames no column shows."""
    from PySide6 import QtCore

    for timer in page.findChildren(QtCore.QTimer, SCENARIO_TIMER):
        timer.stop()
        timer.deleteLater()
    if hasattr(page, "_run"):
        page._run(False)
    elif page is w.sim_page and w.sim_page.force.active:
        w.sim_page.force.switch_off()
    elif hasattr(page, "transport") and page.transport().run.isChecked():
        page.transport().run.click()


def _rigid_body(tab: str, trial: str = "Spun about the middle", rate: float | None = None, speed: float | None = None):
    """3D rigid body's trial `trial`, live, on tab `tab` (a `view_models.rigid_body` TAB_ name), at its speed; with
    `rate` (rad/s) let go again spinning at it, and with `speed` run at it (the steps a frame grow with both: #574
    item 7, whether its stepping needs a Rust kernel)."""

    def setup(w):
        from vib_tutorial.gui import rigid_body
        from vib_tutorial.gui.live_parts import SPEEDS
        from vib_tutorial.view_models import rigid_body as view

        page = w.rigid_body_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(next(t.name for t in rigid_body.TRIALS if t.name.startswith(trial)))  # starts it
        page.tabs.setCurrentIndex(getattr(view, tab))
        if speed is not None:
            page.speed.setCurrentIndex(SPEEDS.index(speed))
        if rate is not None:
            page.rate.setValue(rate)  # lets it go again
            page._run(True)
        return page, float(page.speed.currentData())

    return setup


def _random(tab: str):
    """Random vibration's first trial at its fastest, 100×, on tab `tab` (a `view_models.random_vibration` TAB_
    name): the most steps a frame the page takes."""

    def setup(w):
        from vib_tutorial.course.random_trials import TRIALS
        from vib_tutorial.view_models import random_vibration as view

        page = w.random_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(TRIALS[0].name)  # starts it
        page.speed.setCurrentIndex(view.SPEEDS.index(100.0))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 100.0

    return setup


def _gyroscope(tab: str):
    def setup(w):
        from vib_tutorial.gui import gyroscope

        page = w.gyroscope_page
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(gyroscope.TRIALS[0].name)  # starts it
        page.tabs.setCurrentIndex(getattr(gyroscope, tab))  # a TAB_ name
        if not page.running:
            page.run_button.click()
        return page, gyroscope.PLAYBACK[page.speed.currentIndex()]

    return setup


def _sdof_law(model: str, ghost: bool = True, tab: str = "TAB_ENERGY", trial: str = "Ringing down"):
    """The Single oscillator's `trial` under damping law `model` (a `Model` name), the viscous ghost on or off,
    on tab `tab` (a `view_models.sdof` TAB_ name), at 1× (#478: hysteretic reported slow on the Mac)."""

    def setup(w):
        from vib_tutorial.core.damping_models import MODELS, Model
        from vib_tutorial.gui import sdof
        from vib_tutorial.view_models import sdof as view

        page = w.sdof_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(sdof.TRIALS) if t.name.startswith(trial)))
        page.model.setCurrentIndex(MODELS.index(Model[model]))  # a live change: the run carries on
        page.ghost_on.setChecked(ghost)
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _live_bases(trial: str, tab: str):
    """Coordinates & bases' trial `trial`, live (its frame loop steps the masses), on tab `tab` (a
    `view_models.bases` TAB_ name), at 1× (#478 Phase 4)."""

    def setup(w):
        from vib_tutorial.gui import bases
        from vib_tutorial.view_models import bases as view

        page = w.bases_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(bases.TRIALS) if t.name.startswith(trial)))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _live_state(trial: str, tab: str):
    """State-space modes' trial `trial`, live (its frame loop steps the masses), on tab `tab` (a
    `view_models.state_space` TAB_ name), at 1× (#478 Phase 4)."""

    def setup(w):
        from vib_tutorial.gui import state_space
        from vib_tutorial.view_models import state_space as view

        page = w.state_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(state_space.TRIALS) if t.name.startswith(trial)))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _undamped_pluck(tab: str):
    """State-space modes with no damping and m₂ plucked from the end of its travel (the user's slow case,
    2026-11-27): the motion never dies away, so the masses' path stays a full Lissajous and the coordinates fill
    their window."""

    def setup(w):
        import numpy as np

        from vib_tutorial.view_models import state_space as view

        page = w.state_page
        w.pages.setCurrentWidget(page)
        page.c.setValue(0.0)
        page.tabs.setCurrentIndex(getattr(view, tab))
        page.live.hold(np.array([0.0, view.REACH]))
        page.live.let_go()
        page._run(True)
        return page, 1.0

    return setup


def _turning_arrows(trial: str, tab: str):
    """`_live_bases`, with v₁ held and turned the whole time as a drag turns it (the page's own `_on_arrow_moved`,
    about once a frame), so the plane and the coordinates' whole window are described again each step."""
    base = _live_bases(trial, tab)

    def setup(w):
        from PySide6 import QtCore

        from vib_tutorial.view_models.bases import ARROW

        page, speed = base(w)
        timer = QtCore.QTimer(page)
        timer.setObjectName(SCENARIO_TIMER)  # `stop` stops it with the scenario
        turn = {"deg": 0.0}

        def step() -> None:
            turn["deg"] = (turn["deg"] + 0.5) % 90.0  # 0° to 90° and round again, clear of v₂ at 135°
            a = math.radians(turn["deg"])
            page._on_arrow_moved(0, ARROW * math.cos(a), ARROW * math.sin(a))

        timer.timeout.connect(step)
        timer.start(16)
        page.plane.held = 0  # v₁ held, as by a hand: the page draws what a drag draws
        return page, speed

    return setup


def _live_pendulum(trial: str, tab: str):
    """Pendulums' trial `trial`, live (its frame loop steps the pendulum), on tab `tab` (a `view_models.pendulum`
    TAB_ name), at 1× (#478 Phase 4)."""

    def setup(w):
        from vib_tutorial.gui import pendulum
        from vib_tutorial.view_models import pendulum as view

        page = w.pendulum_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(pendulum.TRIALS) if t.name.startswith(trial)))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _live_forcing(trial: str, tab: str):
    """Forcing an oscillator's trial `trial`, live (its frame loop steps the mass), on tab `tab` (a
    `view_models.forcing` TAB_ name), at 1× (#478 Phase 4)."""

    def setup(w):
        from vib_tutorial.gui import forcing
        from vib_tutorial.view_models import forcing as view

        page = w.forcing_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(forcing.TRIALS) if t.name.startswith(trial)))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _live_deriving(trial: str, tab: str):
    """Deriving the equations' trial `trial`, live (its frame loop steps the disc on the block or the double
    pendulum), on tab `tab` (a `view_models.deriving` TAB_ name), at 1× (#478 Phase 4)."""

    def setup(w):
        from vib_tutorial.gui import deriving
        from vib_tutorial.view_models import deriving as view

        page = w.deriving_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(deriving.TRIALS) if t.name.startswith(trial)))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _live_isolation(trial: str, tab: str):
    """Vibration isolation's trial `trial`, live (its frame loop steps the machine), on tab `tab` (a
    `view_models.isolation` TAB_ name), at 1× (#478 Phase 4)."""

    def setup(w):
        from vib_tutorial.gui import isolation
        from vib_tutorial.view_models import isolation as view

        page = w.isolation_page
        w.pages.setCurrentWidget(page)
        page.load_trial(next(i for i, t in enumerate(isolation.TRIALS) if t.name.startswith(trial)))
        page.tabs.setCurrentIndex(getattr(view, tab))
        return page, 1.0

    return setup


def _live_trial(attribute: str, trial: str, tab: int):
    """A live page's trial `trial` (which starts it) on tab `tab`, at the speed the trial leaves it: the pages built on
    `live_parts.run_row`, whose speed box holds each speed as its data."""

    def setup(w):
        page = getattr(w, attribute)
        w.pages.setCurrentWidget(page)
        page.trials.combo.pick(trial)  # starts it
        page.tabs.setCurrentIndex(tab)
        if not page.running:
            page.run_button.click()
        return page, float(page.speed.currentData())

    return setup


def _builder(trial: str, tab: str):
    from vib_tutorial.view_models import rotor_builder as view

    return _live_trial("rotor_builder_page", trial, getattr(view, tab))


def _diagnostics(trial: str, tab: str):
    from vib_tutorial.course import diagnostics_trials

    return _live_trial("diagnostics_page", trial, getattr(diagnostics_trials, tab))


def _modal_test(trial: str, tab: str):
    from vib_tutorial.view_models import modal_test as view

    return _live_trial("test_page", trial, getattr(view, tab))


def _oma(trial: str, tab: str):
    from vib_tutorial.view_models import oma as view

    return _live_trial("oma_page", trial, getattr(view, tab))


def _updating(trial: str, tab: str):
    from vib_tutorial.view_models import updating as view

    return _live_trial("updating_page", trial, getattr(view, tab))


def _planning(trial: str, tab: str):
    from vib_tutorial.view_models import planning as view

    return _live_trial("planning_page", trial, getattr(view, tab))


def _control(trial: str, tab: str):
    from vib_tutorial.view_models import active_control as view

    return _live_trial("active_control_page", trial, getattr(view, tab))


def _variability(trial: str, tab: str):
    from vib_tutorial.view_models import variability as view

    return _live_trial("variability_page", trial, getattr(view, tab))


def _frame_builder(trial: str, tab: str):
    from vib_tutorial.view_models import frame_builder as view

    return _live_trial("frame_page", trial, getattr(view, tab))


def _signals(trial: str, tab: str):
    from vib_tutorial.view_models import signals as view

    return _live_trial("signals_page", trial, getattr(view, tab))


def _shock(trial: str, tab: str):
    from vib_tutorial.view_models import shock as view

    return _live_trial("shock_page", trial, getattr(view, tab))


def _rotor_measurements(trial: str, tab: str):
    from vib_tutorial.view_models import rotor_measurements as view

    return _live_trial("rotor_measurements_page", trial, getattr(view, tab))


def _measurements_kept_mac(w):
    """The split critical's run finished (stepped through before timing), its MAC kept, then run again live on the
    MAC tab: the kept curves under the growing ones (#705)."""
    from vib_tutorial.view_models import rotor_measurements as view

    page = w.rotor_measurements_page
    w.pages.setCurrentWidget(page)
    page.trials.combo.pick("45° probes on a split critical")
    page.tabs.setCurrentIndex(view.TAB_MAC)
    while page.live is not None and not page.live.finished:
        page.step(5.0)
    page.keep_mac_button.click()
    page.reset()
    if not page.running:
        page.run_button.click()
    return page, float(page.speed.currentData())


def _substructuring_time(w):
    """Substructuring's Time response tab, a step at the tip: the full chain and its reduction stepped together."""
    page = w.cms_page
    w.pages.setCurrentWidget(page)
    page.trials.combo.pick("Cut at m4, one mode each")
    page.tabs.setCurrentWidget(page.time)
    if not page.time.force.on:
        page.time.button.click()
    return page, float("nan")  # its own pace


SCENARIOS = (
    Scenario("Simulation: 4 masses, resonance building up", "baseline: the first trial", _sim_trial),
    Scenario("Simulation: 8 masses at 1e8 N/m, 50 Hz", "#202 linear steps in Rust, #203 strip chart", _stiff(0.0)),
    Scenario(
        "Simulation: the same with 0.5 N friction", "#92 budget, #95 friction kernel, #96 off thread", _stiff(0.5)
    ),
    Scenario(
        "Duffing: hardening spring swept, 20×",
        "#478's live oscillator: FOH + Newton in Rust, the response landed as it sweeps",
        _duffing("Hardening spring: up, then down", 20.0),
    ),
    Scenario(
        "Fluid–structure: a cylinder ringing in water, its flow drawn",
        "#478's live cylinder: the potential flow moved and faded every frame",
        _fluid("A cylinder in water", 1.0),
    ),
    Scenario(
        "Fluid–structure: a tuned liquid damper driven, 50×",
        "#478's live tank on its structure: FOH steps, the surface redrawn, the dwell kept up to date",
        _fluid("A tuned liquid damper", 50.0),
    ),
    Scenario(
        "Self-excited: a cylinder locked in, its wake drawn",
        "#478's live wake oscillator: RK4 steps, the wake trailed every frame",
        _self_excited("Lock-in", 1.0),
    ),
    Scenario(
        "Self-excited: a square galloping, 20×, Amplitude tab",
        "#478's live section: RK4 steps, the swing measured as it settles",
        _self_excited("Galloping's hysteresis", 20.0),
    ),
    Scenario(
        "Active control: sensor and actuator apart, Root locus tab",
        "#478's live chain and loop: FOH steps, saturating at the limit, the locus redrawn each frame (#478 Phase 5)",
        _control("Sensor and actuator apart", "TAB_LOCUS"),
        seconds=2.5,
    ),
    Scenario(
        "Torsional: the gears' own mode, 1×",
        "the tooth-pass resolved: the Newton stepper at 7.6 µs",
        _torsional("The gears' own mode"),
        seconds=2.5,
    ),
    Scenario(
        "Torsional: the run-up through a critical, Criticals tab",
        "the interference diagram traced as it runs",
        _torsional("Run up through a critical"),
        seconds=2.5,
    ),
    Scenario(
        "Jeffcott: the run-up through the critical, Response tab",
        "the live rotor in 3D, its free-body diagram and the Bode plot built as it runs (#478)",
        _jeffcott("Through the critical"),
        seconds=2.5,
    ),
    Scenario(
        "Jeffcott: the off-center disk at speed, Campbell tab",
        "the gyroscopic rotor stepped at speed, the Campbell diagram drawn",
        _jeffcott("Tap it at speed", tab=1),
        seconds=2.5,
    ),
    Scenario(
        "Rotor stability: a shaft stiffer one way",
        "the asymmetric shaft's split step in Python (rotor_simulator), its growth live (#689 item 3)",
        _stability("A shaft stiffer one way"),
        seconds=2.5,
    ),
    Scenario(
        "Rotor stability: partial rub",
        "the rub's contact stepped live (RubSteps in Rust) (#689 item 3)",
        _stability("Partial rub"),
        seconds=2.5,
    ),
    Scenario(
        "Rotor stability: full rub",
        "a tight seal's full rub, backward whirl (#689 item 3)",
        _stability("Full rub"),
        seconds=2.5,
    ),
    Scenario(
        "Rotor stability: oil whirl in plain bearings, Waterfall tab",
        "the whole oil film stepped live, the waterfall stacked as it runs (#478)",
        _stability("Oil whirl, then whip"),
        seconds=2.5,
    ),
    Scenario(
        "Bearings: oil whip past its onset, the film's pressure drawn",
        "the whole oil film stepped live, the journal and its pressure drawn each frame (#478)",
        _bearings("Push it, past the onset"),
        seconds=2.5,
    ),
    Scenario(
        "Rotor builder: an overhung fan run up, Response tab",
        "the built rotor stepped in its Ritz basis, bending shaded, the Bode dots landing as it runs (#478 Phase 5)",
        _builder("An overhung fan run up", "TAB_RESPONSE"),
        seconds=2.5,
    ),
    Scenario(
        "Rotor builder: a stepped compressor rotor, Campbell tab",
        "the largest built rotor live, the Campbell diagram and ζ beside it (#478 Phase 5)",
        _builder("A stepped compressor rotor", "TAB_CAMPBELL"),
        seconds=2.5,
    ),
    Scenario(
        "Machinery diagnostics: outer race defect, Gear & bearing tab",
        "the casing stepped at 20 kHz, balls rolling, the spectrum and envelope built from the record (#478 Phase 5)",
        _diagnostics("Outer race defect", "TAB_GEAR"),
        seconds=2.5,
    ),
    Scenario(
        "Machinery diagnostics: a run-up through a resonance, Run-up tab",
        "the frequency and order maps built as the speed climbs (#478 Phase 5)",
        _diagnostics("A run-up through a resonance", "TAB_RUNUP"),
        seconds=2.5,
    ),
    Scenario(
        "Machinery diagnostics: Newkirk, then Morton, Shaft tab",
        "the probes' orbit and the 1X vector's polar trend as it spirals (#478 Phase 5)",
        _diagnostics("Newkirk, then Morton", "TAB_SHAFT"),
        seconds=2.5,
    ),
    Scenario(
        "Virtual modal test: burst random, Measurement tab",
        "the chain shaken live, its free body, the strip and the block filling (#478 Phase 5)",
        _modal_test("Burst random needs no window", "TAB_MEASUREMENT"),
        seconds=2.5,
    ),
    Scenario(
        "Virtual modal test: friction's linearity check, Measurement tab",
        "the stick-slip chain stepped by the simulator, struck as it runs (#478 Phase 5)",
        _modal_test("Friction: the linearity check", "TAB_MEASUREMENT"),
        seconds=2.5,
    ),
    Scenario(
        "Operational modal analysis: a machine near a mode, Spectrum tab",
        "the chain shaken live at 100×, its four accelerometers' strip and s₁ building (#478 Phase 5)",
        _oma("A machine near a mode", "TAB_SPECTRUM"),
        seconds=2.5,
    ),
    Scenario(
        "Model updating: one mass 20 % too heavy, Correlation tab",
        "the structure and the model driven side by side, live (#478 Phase 5)",
        _updating("One mass 20 % too heavy", "TAB_CORRELATION"),
        seconds=2.5,
    ),
    Scenario(
        "Test planning: an ODS at mode 2's frequency, ODS tab",
        "the eight-mass chain live, the ODS building and the spectrum's dots (#478 Phase 5)",
        _planning("An ODS at mode 2's frequency", "TAB_ODS"),
        seconds=2.5,
    ),
    Scenario(
        "Variability: one blade mistuned, Forced tab",
        "the bladed ring live, every blade's shade and the bars each frame (#478 Phase 5)",
        _variability("Mistune one blade", "TAB_FORCED"),
        seconds=2.5,
    ),
    Scenario(
        "Variability: a sweep through the band at 10×, Forced tab",
        "the ring swept, its peaks building (#478 Phase 5)",
        _variability("Forced response: one blade takes more", "TAB_FORCED"),
        seconds=2.5,
    ),
    Scenario(
        "Single oscillator: live, a sweep building its FRF",
        "the live mass, its free-body diagram and the recorder (#478)",
        _live_sdof("Building the frequency response"),
    ),
    *(
        Scenario(
            f"Single oscillator: ringing down, {law.lower()}{'' if ghost else ', no ghost'}, Energy tab",
            "a damping law's run beside its viscous ghost (#478: hysteretic reported slow on the Mac)",
            _sdof_law(law, ghost),
        )
        for law, ghost in (
            ("VISCOUS", True),
            ("HYSTERETIC", True),
            ("HYSTERETIC", False),
            ("COULOMB", True),
            ("ZENER", True),
        )
    ),
    Scenario(
        "Single oscillator: ringing down, hysteretic, Loop & loss tab",
        "the loop redrawn each frame beside each law's (#478)",
        _sdof_law("HYSTERETIC", tab="TAB_LOOP"),
    ),
    Scenario(
        "Single oscillator: driven sweep, hysteretic, Frequency response tab",
        "its c following the drive's frequency (#478)",
        _sdof_law("HYSTERETIC", tab="TAB_FRF", trial="Building the frequency response"),
    ),
    *(
        Scenario(
            f"Pendulums: nearly over the top, dying away, {name} tab",
            "the live pendulum, its moments and the tab's live plot (#478 Phase 4)",
            _live_pendulum("Nearly over the top", tab),
        )
        for name, tab in (("Period", "TAB_PERIOD"), ("Phase plane", "TAB_PHASE"), ("Energy", "TAB_ENERGY"))
    ),
    Scenario(
        "Deriving the equations: the disc breaks the block loose, Two ways tab",
        "the disc on the block stick-slipping, both free-body diagrams and the contact force from the run (#478 "
        "Phase 4)",
        _live_deriving("The disc breaks it loose", "TAB_TWO_WAYS"),
    ),
    Scenario(
        "Deriving the equations: let go from 120° and 150°, Energy tab",
        "the double pendulum with its ghost and twin, both bobs' diagrams and the energy balance (#478 Phase 4)",
        _live_deriving("Let go from 120", "TAB_ENERGY"),
    ),
    Scenario(
        "Forcing an oscillator: a rectangular pulse, Convolution tab",
        "the mass, its forces, and Duhamel's integral redrawn from the record every frame, its axes held (#478 Phase 4)",
        _live_forcing("Watch the convolution", "TAB_CONV"),
    ),
    Scenario(
        "Forcing an oscillator: a square wave at a third, Harmonics tab",
        "the wave's harmonics fitted from the steady run 4 times a second (#478 Phase 4)",
        _live_forcing("A square wave at a third", "TAB_HARM"),
    ),
    Scenario(
        "Vibration isolation: soft mounts at speed, Transmissibility tab",
        "the machine, its forces and the 25 Hz traces every frame, a dwell landing (#478 Phase 4)",
        _live_isolation("Soft mounts", "TAB_T"),
    ),
    Scenario(
        "Vibration isolation: running up through resonance, Floor force tab",
        "the floor force built turn by turn as the speed climbs (#478 Phase 4)",
        _live_isolation("Running up", "TAB_FORCE"),
    ),
    Scenario(
        "Vibration isolation: the floor shaking, Transmissibility tab",
        "the floor drawn moving under the mounts (#478 Phase 4)",
        _live_isolation("The floor shakes", "TAB_T"),
    ),
    Scenario(
        "Coordinates & bases: one mass plucked, Coupling tab",
        "the two masses, the plane's path and the coordinates redescribed every frame (#478 Phase 4)",
        _live_bases("Pluck one mass", "TAB_COUPLING"),
    ),
    Scenario(
        "Coordinates & bases: one mass plucked, v₁ turning, Coupling tab",
        "an arrow dragged as it runs: the plane and the whole window redescribed each frame (#478 Phase 4)",
        _turning_arrows("Pluck one mass", "TAB_COUPLING"),
    ),
    Scenario(
        "Coordinates & bases: one arrow along x₁, One arrow tab",
        "one arrow, a reduced basis, its frequency measured as it runs (#478 Phase 4)",
        _live_bases("One arrow along", "TAB_RAIL"),
    ),
    Scenario(
        "State-space modes: started in mode 2 of M and K, Sizes tab",
        "the masses, three planes' paths, the four coordinates and both bases' sizes every frame (#478 Phase 4)",
        _live_state("The dampers couple the modes of M and K", "TAB_SIZES"),
    ),
    Scenario(
        "State-space modes: m₁ pulled, each mass's coordinates, Matrices tab",
        "the masses, three planes' paths and the four coordinates every frame (#478 Phase 4)",
        _live_state("Each mass", "TAB_MATRICES"),
    ),
    Scenario(
        "State-space modes: no damping, m₂ plucked from the end of its travel, Matrices tab",
        "the user's slow case: paths that never shrink, on all three planes and the coordinates (#478 Phase 4)",
        _undamped_pluck("TAB_MATRICES"),
    ),
    Scenario(
        "Quarter-car: a car on an average road, PSDs tab",
        "the car driving live, its free body, the trace and the PSD building (#478 Phase 5)",
        _live_trial("quarter_car_page", "A car on an average road", 0),
    ),
    Scenario(
        "Quarter-car: half a car, Half car tab",
        "the half car driving live, pitching, both wheels on the trace (#478 Phase 5)",
        _live_trial("quarter_car_page", "Half a car", 2),
    ),
    Scenario(
        "Fatigue: a bracket on a shaken base, Damage tab",
        "the bracket shaking live, its free body, the stress and Miner's sum growing (#478 Phase 5)",
        _live_trial("fatigue_page", "A bracket on a shaken base", 2),
    ),
    Scenario(
        "Fatigue: rainflow a cycle at a time, Rainflow tab",
        "the count drawn every frame the reversals change, slowed to 0.02× (#478 Phase 5)",
        _live_trial("fatigue_page", "Rainflow, a cycle at a time", 0),
    ),
    Scenario(
        "Vibro-acoustics: a shaker sweep on a steel panel, Radiation tab",
        "the panel and its slice live, its forces, a point landing about every second at 200× (#478 Phase 5)",
        _live_trial("acoustics_page", "A shaker on a steel panel", 0),
    ),
    Scenario(
        "Vibro-acoustics: above coincidence, Radiation tab",
        "the panel at 6.3 kHz and its beams of sound, animated at the drive's phase (#478 Phase 5)",
        _live_trial("acoustics_page", "Above coincidence", 0),
    ),
    Scenario(
        "Continuous systems: a string shaken, its dispersion plot",
        "both bodies live and sampled for the Dispersion plot (#478 Phase 4)",
        _live_continuum("Building the dispersion curve"),
    ),
    Scenario(
        "Continuous systems: a plate pushed at a point",
        "the plate's image and its nodal lines every frame (#478 Phase 4)",
        _live_continuum("A plate's nodal lines"),
    ),
    Scenario("Gyroscope: the first trial, Potential tab", "the well redrawn as it runs", _gyroscope("TAB_POTENTIAL")),
    Scenario("Gyroscope: the first trial, Path tab", "the path from above as it runs", _gyroscope("TAB_PATH")),
    Scenario(
        "3D rigid body: the first trial, Components tab",
        "its legend kept between frames (#409 P-4: 38 fps)",
        _rigid_body("TAB_COMPONENTS"),
    ),
    Scenario(
        "3D rigid body: a kick from rest, Energy tab",
        "the live body, its vectors and the energy balance (#478 Phase 4)",
        _rigid_body("TAB_ENERGY", "A kick from rest"),
    ),
    Scenario(
        "3D rigid body: 30 rad/s at 5×, Components tab",
        "the page's fastest spin: ~160 NumPy RK4 steps a frame (#574 item 7: a Rust kernel?)",
        _rigid_body("TAB_COMPONENTS", rate=30.0, speed=5.0),
    ),
    Scenario(
        "Machinery diagnostics: a cracked shaft run up, Shaft tab",
        "the breathing crack stepped through the run-up, its waterfall stacked (#689 item 3)",
        _diagnostics("A cracked shaft run up", "TAB_SHAFT"),
    ),
    Scenario(
        "Frame builder: resonance from rest, Response tab",
        "the frame stepped live in its modes, member forces colored (#689 item 3)",
        _frame_builder("Resonance from rest", "TAB_RESPONSE"),
    ),
    Scenario(
        "Substructuring: a step at the tip, Time response tab",
        "the full chain and its reduction stepped side by side in Python (#689 item 3)",
        _substructuring_time,
    ),
    Scenario(
        "Signals & spectra: a chirp's spectrogram",
        "the spectrogram's columns landing as it runs (#689 item 3)",
        _signals("A chirp's spectrogram", "TAB_SPECTROGRAM"),
    ),
    Scenario(
        "Shock: base isolation, Building tab",
        "the isolated building stepped through the quake (#689 item 3)",
        _shock("Base isolation", "TAB_BUILDING"),
    ),
    Scenario(
        "Rotor measurements: a fast run-up, Bode tab",
        "the run-up's tracking filter and Bode plot as it runs (#689 item 3)",
        _rotor_measurements("A fast run-up", "TAB_BODE"),
    ),
    Scenario(
        "Rotor measurements: the split critical, Fit tab",
        "8 sensors' vectors landing, the fit and its stabilization diagram redone as they do (#705 step 6)",
        _rotor_measurements("45° probes on a split critical", "TAB_FIT"),
    ),
    Scenario(
        "Rotor measurements: the split critical, MAC tab, a MAC kept",
        "the MAC against the speed growing over a kept layout's (#705 step 6)",
        _measurements_kept_mac,
    ),
    Scenario(
        "Random vibration: base shake at 100×, PSD tab",
        "the chain shaken live, ~32,000 steps a frame, Welch's blocks landing (#478 Phase 4)",
        _random("TAB_PSD"),
    ),
    Scenario(
        "Random vibration: base shake at 100×, Statistics tab",
        "the histograms and the table redrawn four times a second (#478 Phase 4)",
        _random("TAB_STATISTICS"),
    ),
)


class PaintSplit:
    """Each plot's repaint time, while `on`: pyqtgraph's views (every plot) timed round their paintEvent."""

    def __init__(self) -> None:
        from pyqtgraph.widgets.GraphicsView import GraphicsView

        self.on = False
        self.ms: dict[str, float] = {}
        self._names: dict[int, str] = {}
        self._cls = GraphicsView
        self._paint = GraphicsView.paintEvent
        split = self

        def paintEvent(view, event):
            if not split.on:
                return split._paint(view, event)
            began = time.perf_counter()
            try:
                return split._paint(view, event)
            finally:
                key = id(view)
                name = split._names.get(key)
                if name is None:
                    name = split._names[key] = _view_name(view)
                split.ms[name] = split.ms.get(name, 0.0) + (time.perf_counter() - began) * 1e3

        GraphicsView.paintEvent = paintEvent

    def take(self) -> dict[str, float]:
        """The times gathered since the last take, and a fresh start (a new page may reuse an id)."""
        ms, self.ms, self._names = self.ms, {}, {}
        return ms

    def uninstall(self) -> None:
        self._cls.paintEvent = self._paint


class CurveStrokes:
    """Each curve's strokes while `on` (`PlotCurveItem.paint`), held ones (a pixmap kept, `DeviceCoordinateCache`)
    apart: Qt calls a held curve's paint only to draw its pixmap again. Installed before the window is built."""

    def __init__(self) -> None:
        import pyqtgraph as pg
        from PySide6 import QtWidgets

        self.on = False
        self.held = [0, 0.0]  # strokes, ms
        self.free = [0, 0.0]
        self._cls = pg.PlotCurveItem
        self._paint = pg.PlotCurveItem.paint
        no_cache = QtWidgets.QGraphicsItem.CacheMode.NoCache
        strokes = self

        def paint(curve, *args):
            if not strokes.on:
                return strokes._paint(curve, *args)
            began = time.perf_counter()
            try:
                return strokes._paint(curve, *args)
            finally:
                tally = strokes.free if curve.cacheMode() == no_cache else strokes.held
                tally[0] += 1
                tally[1] += (time.perf_counter() - began) * 1e3

        pg.PlotCurveItem.paint = paint

    def take(self) -> tuple[list, list]:
        taken, self.held, self.free = (self.held, self.free), [0, 0.0], [0, 0.0]
        return taken

    def uninstall(self) -> None:
        self._cls.paint = self._paint


def stroke_row(label: str, held: list, free: list, frames: int) -> str:
    """A scenario's curve strokes a frame, held and not, with their ms a frame."""
    n = max(frames, 1)
    return f"| {label} | {held[0] / n:.1f} | {held[1] / n:.1f} | {free[0] / n:.1f} | {free[1] / n:.1f} |"


class PlaceTimer:
    """Each legend placement's time (`legend_place.Placer.place`, on its own timer between frames), while `on`.
    Installed before the window is built: a placer's timer holds the method it was given then."""

    def __init__(self) -> None:
        from vib_tutorial.gui import legend_place

        self.on = False
        self.ms: list[float] = []
        self._cls = legend_place.Placer
        self._place = legend_place.Placer.place
        timer = self

        def place(placer):
            if not timer.on:
                return timer._place(placer)
            began = time.perf_counter()
            try:
                return timer._place(placer)
            finally:
                timer.ms.append((time.perf_counter() - began) * 1e3)

        legend_place.Placer.place = place

    def take(self) -> list[float]:
        ms, self.ms = self.ms, []
        return ms

    def uninstall(self) -> None:
        self._cls.place = self._place


def _view_name(view) -> str:
    """A plot's title, its axes' labels, or its accessible name, for the paint split."""
    from vib_tutorial.gui import frame_stats

    name = frame_stats._plot_name(view).removeprefix("plot ")
    if name == type(view).__name__ and view.accessibleName():
        name = view.accessibleName()
    if name == type(view).__name__:
        for item in view.scene().items() if view.scene() is not None else ():
            label = getattr(item, "labelText", "")
            if label:
                return frame_stats._plain(label)[:60]
    return name


def split_rows(label: str, ms: dict[str, float], frames: list[dict[str, str]], top: int = 6) -> list[str]:
    """Where a scenario's paint went, a frame's ms by plot, the costliest `top` and the rest as "other"."""
    n = len(frames)
    if n == 0:
        return []
    paint = sum(float(f["paint_ms"]) for f in frames) / n
    ranked = sorted(ms.items(), key=lambda kv: -kv[1])
    cells = [f"{name} {total / n:.1f}" for name, total in ranked[:top]]
    rest = sum(total for _, total in ranked[top:]) / n
    if rest >= 0.05:
        cells.append(f"{len(ranked) - top} more plots {rest:.1f}")
    other = paint - sum(ms.values()) / n
    cells.append(f"other {max(other, 0.0):.1f}")
    return [f"| {label} | {paint:.1f} | " + "; ".join(cells) + " |"]


def wait(app, seconds: float) -> None:
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        app.processEvents()
        time.sleep(0.001)


def startup(app_path: str, out: Path) -> list[str]:
    """The packaged app's start-up, cold then warm, as the release workflow's smoke test records it."""
    rows = [
        "| Run | To first window (s) | Since Python start (s) | MainWindow built (s) |",
        "| --- | --- | --- | --- |",
    ]
    for run in ("cold", "warm"):
        path = out / f"startup-{run}.json"
        path.unlink(missing_ok=True)
        env = dict(os.environ, VIB_TUTORIAL_STARTUP_FILE=str(path), VIB_TUTORIAL_LAUNCHED_AT=f"{time.time():.3f}")
        env.pop("VIB_FRAME_STATS", None)
        subprocess.run([app_path, "--smoke-test"], env=env, timeout=120, check=False)
        if not path.exists():
            rows.append(f"| {run} | (no window painted) | | |")
            continue
        t = json.loads(path.read_text())
        rows.append(f"| {run} | {t.get('launch', float('nan')):.2f} | {t['python']:.2f} | {t['window']:.2f} |")
    return rows


def _med_p95(frames: list[dict[str, str]], column: str) -> str:
    """`median / 95th percentile` of a column over the frames that have it ("" if none: not a live page)."""
    values = np.array([float(f[column]) for f in frames if f.get(column)])
    return f"{np.median(values):.1f} / {np.percentile(values, 95):.1f}" if values.size else ""


def summarize(frames: list[dict[str, str]], asked: float) -> str:
    if len(frames) < 2:
        return f"| {len(frames)} frames | | | | | | | |"
    iv = np.array([float(f["interval_ms"]) for f in frames])
    iv = iv[np.isfinite(iv)]
    work = np.array([float(f["work_ms"]) for f in frames])
    paint = np.array([float(f["paint_ms"]) for f in frames])
    fps = 1000.0 / iv.mean() if iv.size else float("nan")
    late = float(np.mean(iv > 25.0)) if iv.size else 0.0
    sims = [(float(f["wall_s"]), float(f["sim_t"])) for f in frames if f["sim_t"]]
    # A run that ends inside the window (a run-up through to its coast-down) stops its clock: its speed is up to
    # the frame its clock last moved, not the frozen frames after, which would read as a slow page (#922).
    end = len(sims) - 1
    while end > 0 and sims[end][1] == sims[end - 1][1]:
        end -= 1
    speed = ""
    if end > 0 and sims[end][0] > sims[0][0]:
        ran = (sims[end][1] - sims[0][1]) / (sims[end][0] - sims[0][0])
        speed = f"{ran:.2f}× of {asked:g}×" if math.isfinite(asked) else f"{ran:.3g}×"
        if end < len(sims) - 1:
            speed += f", ended at {sims[end][0] - sims[0][0]:.1f} s"
    return (
        f"| {fps:.1f} | {np.median(work):.1f} / {np.percentile(work, 95):.1f} "
        f"| {_med_p95(frames, 'step_ms')} | {_med_p95(frames, 'draw_ms')} "
        f"| {np.median(paint):.1f} / {np.percentile(paint, 95):.1f} | {late:.0%} | {speed} |"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("only", nargs="*", help="run only the scenarios whose label has one of these (any case)")
    parser.add_argument("--seconds", type=float, default=8.0, help="s of frames counted per scenario")
    parser.add_argument("--out", default="timings", help="folder for frames.csv and report.md")
    parser.add_argument("--theme", default="Light")
    parser.add_argument("--size", default="1440x900", help="the window's size in logical pixels (fits the screen)")
    parser.add_argument("--app", help="a packaged app's executable: time its start-up, cold then warm")
    parser.add_argument("--offscreen", action="store_true", help="no display (to try the script, not to measure)")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "frames.csv"
    os.environ["VIB_FRAME_STATS"] = str(csv_path)  # read when the window is built
    if args.offscreen:
        os.environ["QT_QPA_PLATFORM"] = "offscreen"

    from PySide6 import QtGui

    from vib_tutorial import gui
    from vib_tutorial.gui import frame_stats
    from vib_tutorial.gui.main_window import MainWindow

    app = gui.make_app(args.theme)
    split = PaintSplit()  # before any plot is built: PySide looks up a view's paintEvent when it's made
    placing = PlaceTimer()
    strokes = CurveStrokes()
    w = MainWindow()
    width, height = (int(x) for x in args.size.split("x"))
    screen = app.primaryScreen()
    room = screen.availableGeometry()
    w.resize(min(width, room.width()), min(height, room.height() - 40))
    w.show()
    wait(app, 1.0)

    lines = [
        "## Frame timings",
        "",
        f"{platform.platform()}, {platform.machine()}, Python {platform.python_version()}; "
        f"screen {screen.size().width()}×{screen.size().height()} @{screen.devicePixelRatio():g}x, "
        f"{screen.refreshRate():.0f} Hz; window {w.width()}×{w.height()}; theme {args.theme}; "
        f"pixmap cache {QtGui.QPixmapCache.cacheLimit() / 1024:g} MB; git {_git_head()}",
        "",
    ]
    picked = [s for s in SCENARIOS if not args.only or any(o.lower() in s.label.lower() for o in args.only)]

    asked: dict[str, float] = {}
    painted: dict[str, dict[str, float]] = {}
    placed: dict[str, list[float]] = {}
    stroked: dict[str, tuple[list, list]] = {}
    for s in picked:
        print(f"{s.label} …", flush=True)
        try:
            page, asked[s.label] = s.setup(w)
        except Exception as e:  # a page changed under the script: say so, and carry on
            print(f"  failed to set up: {e!r}")
            asked[s.label] = float("nan")
            continue
        wait(app, SETTLE_S)
        stats = frame_stats.STATS
        assert stats is not None, "VIB_FRAME_STATS was set before the window was built"
        split.take()
        placing.take()
        strokes.take()
        stats.note("input", MARK + "start " + s.label)
        split.on = placing.on = strokes.on = True
        counted = min(args.seconds, s.seconds or args.seconds)
        wait(app, counted)
        split.on = placing.on = strokes.on = False
        stats.note("input", MARK + "end " + s.label)
        painted[s.label] = split.take()
        placed[s.label] = [counted, *placing.take()]
        stroked[s.label] = strokes.take()
        stop(w, page)
    split.uninstall()
    placing.uninstall()
    strokes.uninstall()
    gui.close_graphics(w)
    frame_stats.uninstall()

    sys.path.insert(0, str(Path(__file__).parent))  # frame_report, beside this script
    rows = importlib.import_module("frame_report").read(str(csv_path))
    frames: dict[str, list[dict[str, str]]] = {}
    current: str | None = None
    for r in rows:
        if r["kind"] == "input" and r["detail"].startswith(MARK):
            what, _, label = r["detail"][len(MARK) :].partition(" ")
            current = label if what == "start" else None
        elif r["kind"] == "frame" and current is not None:
            frames.setdefault(current, []).append(r)
    lines += [
        "Work and paint: median / 95th percentile per frame (ms); late: frames over 25 ms after the last. Step and"
        " draw split a live page's work: stepping the model, and its view model and plots' data (blank: not a live"
        " page).",
        "",
        "| Scenario | What it measures | fps | Work | Step | Draw | Paint | Late | Sim speed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for s in picked:
        lines.append(f"| {s.label} | {s.note} " + summarize(frames.get(s.label, []), asked[s.label]))
    lines += [
        "",
        "### Where the paint goes",
        "",
        "A frame's paint (ms, mean), then each plot's repaint, the costliest first; other: the rest of the window.",
        "",
        "| Scenario | Paint | By plot |",
        "| --- | --- | --- |",
    ]
    for s in picked:
        lines += split_rows(s.label, painted.get(s.label, {}), frames.get(s.label, []))
    lines += [
        "",
        "### Legend placement",
        "",
        "Each legend's placement (#316 B16), on its own timer between frames: how often, and ms each.",
        "",
        "| Scenario | Placements a second | ms each (median / max) |",
        "| --- | --- | --- |",
    ]
    for s in picked:
        seconds, *ms = placed.get(s.label, [1.0])
        each = f"{np.median(ms):.2f} / {max(ms):.2f}" if ms else ""
        lines.append(f"| {s.label} | {len(ms) / seconds:.1f} | {each} |")
    lines += [
        "",
        "### Held curves",
        "",
        "Curve strokes a frame (#409 N-2): held curves should be ~0 (drawn from their pixmaps); ms a frame each.",
        "",
        "| Scenario | Held strokes | Held ms | Other strokes | Other ms |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in picked:
        if s.label in stroked:
            lines.append(stroke_row(s.label, *stroked[s.label], len(frames.get(s.label, []))))
    if args.app:
        lines += ["", "### Packaged start-up", "", *startup(args.app, out)]
    report = "\n".join(lines) + "\n"
    (out / "report.md").write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"Written to {out / 'report.md'}; the frames are in {csv_path}.")
    return 0


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "?"


if __name__ == "__main__":
    sys.exit(main())
