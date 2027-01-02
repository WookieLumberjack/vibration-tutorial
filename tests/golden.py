"""Golden fixtures for the Rust/WASM spike's pages (#689 item 8): what the Python works out, kept as JSON.

The spike (#689 batch 2) ports the Single oscillator and Rotor stability's asymmetric shaft ("A shaft stiffer one
way") to plain Rust. Python stays the reference: each case here runs it and keeps its inputs and outputs in
`tests/golden/<name>.json`, which `tests/test_golden.py` holds the Python to, and which the Rust port's
`cargo test` reads to check itself against the same numbers.

A fixture is `{"about": …, "cases": {name: {"inputs": …, "outputs": …}}}`, everything through `core/plain.py`'s
`to_plain` (a dataclass a dict of its fields, a complex number or array `{"re": …, "im": …}`), and a float that
isn't finite spelled `"nan"`, `"inf"` or `"-inf"`: JSON has none, and Rust's serde_json refuses Python's `NaN`.

The cases:

- `sdof`: the readiness views (`tests/readiness/sdof.py`) on the page's opening state and on a trial of each
  damping law and drive (`SDOF_TRIALS`); three live runs' records (`view_models/live_mass.py`): plucked, the spring
  stiffened while it rings, then driven; plucked against friction (stick–slip); and with a Zener arm, its spring
  changed, the arm taken away and put back while it rings, then driven; and the damping laws matched at f_n
  (`core/damping_models.Matched`) on two oscillators: the matched values, and each law's dynamic stiffness, loss
  factor, energy a cycle, loop, receptance and free decay; two scripted sessions (`view_models/sdof_session.py`):
  a Zener trial plucked, stiffened, grabbed and pulled, then scrubbed; and a hysteretic sweep, each look of the
  recorder's and the points it landed; and `recorder.sweep_frequencies` and `core/sdof.Oscillator` on a few inputs;
  and the views the readiness ones leave out (`_more_views`): the frequency response joined through several points,
  the loop with the spring's force in, the turn, friction stuck, the ring-down, the energy books, the free-body
  diagram and its scale, the grips, and dragging a pole.
- `text`: numbers as the pages print them (`view_models/text.py`) on a table of values.
- `sdof_problems`: the Single oscillator's practice problems, each from 10 seeds: the draws, which the Rust replays
  (it has its own generator), the question they make (its texts exactly, its setup and design as the trials the
  page loads), and `check`'s verdicts on each choice, on a number right and out by each usual slip, or on a spec's
  setup and design.
- `rotor_model`: Rotor stability's rotors (`_rotor_systems`: its six presets and variants reaching a seal, internal
  damping, an overhung disk on anisotropic cross-coupled supports, oil films carrying weight): their matrices,
  stiffness and damping at a few speeds, gravity's load and sag (an asymmetric shaft's by harmonic balance), the
  shaft's shape, `whirl_modes`, a coarse Campbell diagram with its criticals, and `stability_onset`.
- `jeffcott_model`: the Jeffcott rotor page's rotors (`_jeffcott_systems`: its five presets, and variants reaching
  the disk's skew, balance weights on the disk and along the shaft, a lumped shaft, a disk overhung past A on a shaft
  with mass, gravity and internal damping on one): as `rotor_model`'s, with the shaft's reduction (its modes kept),
  the 1X load turning with the shaft, the steady 1X response, the stations' 1X vectors as each probe reads them
  with their phase, and single- and two-plane balancing's influence coefficients and corrections.
- `rotor_live`: Rotor stability's live rotor (`_live_scripts`), run by a script of frames, taps, pushes, speeds
  and live changes through each of the simulator's paths (linear, an asymmetric shaft's split steps, a ring's rub,
  oil films' whole force): its record, its rings' decays, the trip and its waterfall's last blocks.
- `jeffcott_live`: the Jeffcott rotor page's live rotor (`_jeffcott_live_scripts`): through the critical, taps at
  speed and at rest, the long shaft with its mass, weights and the skew put on live, a push let go; its record,
  each rotor's sweep (the tracker's 1X and 2X vectors and peaks, a revolution a point), the rings' peaks and decays.
- `stability`: Rotor stability's state (each trial's and preset's rotor), and its views and session through
  scripted sessions (a trial loaded, taps, a box changed, a push, a preset changed, the speed, the trip and the
  restart), every panel at each checkpoint.
- `stability_problems`: Rotor stability's practice problems, as `sdof_problems`.
- `pendulum`: Pendulums' core (each kind of pendulum and those reaching the core's other paths: its properties,
  exact and Duffing periods, moment, potential, phase curves, orbits, tilted rest and step) and RK4 runs; and live
  pendulums scripted through plucks, live changes (Jθ' kept), a grab mid-swing and a reset: their records, books
  and energy balance.
- `pendulum_views`: Pendulums' views: each trial's state and pendulum; each pendulum's readout, pull, free-body
  diagram, moment, phase plane and Period tab's theory; and live runs as the page makes them, the swings landed on
  the Period tab after each change, the diagrams on their scales and the phase plane at each checkpoint.
- `pendulum_problems`: Pendulums' practice problems, as `sdof_problems`.
- `asymmetric_shaft`: the readiness views (`tests/readiness/stability.py`) on the trial's state; a live run's
  record held at the trial's speed, and a run-up through the band with its waterfall; `growth_rate` on a grid of
  speeds; the onset (`stability_onset`); `whirl_modes` at four speeds (from 100 rpm); the rotating frame's matrices
  (M, C, K, H, G, J) and its state matrix at 1580 rpm, from which `native/models` builds its own; an `AsymmetryChart` grid.
- `forcing`: Forcing an oscillator's core (each pulse's force and impulse, the pulse spectrum `peak_ratio`, the
  impulse and step responses and the step's shape on oscillators either side of critical damping, each wave's
  force, series, response series and exact steady state) and live forced masses scripted through hits, pushes let
  go, pulses, waves changed and stopped, live changes of m and k, a pluck and a reset: their records, books, each
  push's landed peak, the harmonics and the convolution.
- `forcing_views`: Forcing an oscillator's views: each state's info, the Pulse spectrum from made-up peaks and the
  Harmonics tab from made-up harmonics; and live runs as the page makes them (a trial's start, then changes), the
  drive note, Convolution, Harmonics and Pulse spectrum at each checkpoint.
- `forcing_problems`: Forcing an oscillator's practice problems, as `sdof_problems`.
- `deriving`: Deriving the equations' core (the disc on the block, and those reaching its other paths: its
  matrices in both coordinates, modes, accelerations sliding and stuck, contact, pull, and its exact steps through
  stick and slip; the double pendulum's positions, energies, matrices, free-body rows, damping and modes in both
  angles, accelerations, RK4 steps, momenta and speeds) and both live models scripted through plucks, live changes
  (the momenta kept), holds and resets: their records, books and energy balance.
- `modal`: Simulation & modal analysis's core: for six chains (a graded one damped out of proportion, one with a
  mode overdamped, one undamped, one with friction, a free one) the undamped and exact damped modes, coupling, both
  modal coordinate maps, friction's decay, the FRF and transmissibility, modal energies, element forces, a pluck and
  a drag; friction's describing-function responses; the exact modes against the approximation and two sweeps; pole
  matching; and the presets.
- `sim_views`: Simulation & modal analysis's views: for each state (the opening one, each trial's, friction, the
  ground moving, a free chain) its setup and read-back, the modes, table and note both ways, the Frequency response
  tab (every 10th point) and friction's curves, the strip chart's curves and rows, the energy, a release, the
  stride; the Damping tab through landed values, a changed chain and its curves; the clock and the drive's mark.
- `sim_problems`: Simulation & modal analysis's practice problems, as `sdof_problems`.

A record keeps every `EVERY`th row, and the floats 10 significant digits, to keep the fixtures small.

Comparing (`compare`): numbers to a relative 1e-6 of the largest in their array (a fixture written on one machine
holds on another, where BLAS and the eigen-solvers round differently), strings and the rest exactly. A whirl mode's
shape (`shapes` in a `whirl_modes` case) is compared by its MAC with the fixture's, and only where the mode's
frequency is simple: in a repeated one any basis of the pair is as right. `ARBITRARY` names the fields not
compared at all, and why (the whirl cases start at 100 rpm for the same reason).

A trial's note (its text, which the notes and B8 rewrite) is left out wherever a fixture would hold it
(`without_trial_notes`, #950 decision 12): its case is keyed by the trial's name.

Regenerate after a change that moves the numbers on purpose: `VIB_WRITE_GOLDEN=1 uv run pytest
tests/test_golden.py` (`-k <name>` for one fixture), and say why in the commit. Each fixture written records the machine that wrote it
(`"written"`: by, os, arch, cpu; `machine()`), which `compare` leaves out.

A fixture the Rust has blessed (#950 B4, decision 5: `VIB_BLESS=1 cargo test -p vib-models <page>` after its model
changed on purpose; `"written"` by "rust") is the Rust's: the Python neither compares nor rewrites it
(`rust_owned`), since its model no longer matches, and that page's Python unit tests move to Rust with it.
"""

from __future__ import annotations

import cmath
import dataclasses
import importlib.util
import math
import sys
import types
from dataclasses import asdict, replace
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np
import scipy.special

from vib_tutorial.core.damping_models import Matched
from vib_tutorial.core.plain import to_plain

GOLDEN = Path(__file__).parent / "golden"


def machine() -> dict[str, str]:
    """The machine writing a fixture, for its `"written"`: the floating point it holds depends on it."""
    import platform

    cpu = platform.processor()
    try:
        cpu = next(
            line.split(":", 1)[1].strip()
            for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines()
            if line.startswith("model name")
        )
    except (OSError, StopIteration):
        pass
    arch = {"amd64": "x86_64", "arm64": "aarch64"}.get(platform.machine().lower(), platform.machine().lower())
    os_name = {"darwin": "macos", "win32": "windows"}.get(
        sys.platform, "linux" if sys.platform.startswith("linux") else sys.platform
    )
    return {"arch": arch, "by": "python", "cpu": cpu, "os": os_name}


def trial_notes() -> frozenset[str]:
    """Every page's trials' notes (`links.trials_of`), which the fixtures leave out (`without_trial_notes`)."""
    from vib_tutorial.course import links

    return frozenset(note for attr in links.order() for t in links.trials_of(attr) if (note := getattr(t, "note", "")))


def without_trial_notes(data: Any, notes: frozenset[str]) -> Any:
    """`data` with each `"note"` that is one of a trial's `notes` left out (#950 decision 12): a fixture keys a
    trial by its name, so B8's rewrites of the notes don't churn the fixtures, and a reordered trial still can't
    pair with the wrong entry."""
    if isinstance(data, dict):
        return {
            k: without_trial_notes(v, notes)
            for k, v in data.items()
            if not (k == "note" and isinstance(v, str) and v in notes)
        }
    if isinstance(data, list):
        return [without_trial_notes(v, notes) for v in data]
    return data


def rust_owned(kept: dict) -> bool:
    """Whether a fixture is the Rust's: blessed by `vib-models`' tests (the module)."""
    return isinstance(kept, dict) and isinstance(kept.get("written"), dict) and kept["written"].get("by") == "rust"


EVERY = 10  # a record keeps every 10th row: the fixtures stay small, and a port that drifts still shows
SDOF_TRIALS = (  # one trial of each law and drive beside the opening state's viscous ring-down
    "Overdamped: two real poles",
    "A rotating unbalance",
    "Friction at resonance",
    "A viscoelastic loss peak",
    "Hysteretic damping's stand-in, swept",
)
LAWS_ON = (Matched(), Matched(2.0, 900.0, 0.12, 0.004, 2.5))  # the damping laws' oscillators
RTOL = 1e-6
MAC_MIN = 1 - 1e-6
# Fields not compared. At standstill an asymmetric shaft's modes come in pairs whose forward/backward split is
# arbitrary (whirl ±1 by rounding: 3 forward on GitHub's runners, 4 here), and the Stability tab's theory curves
# split the modes so, from 0 rpm: their count differs by machine. A port reproduces the rest.
ARBITRARY = frozenset({"theory_zeta", "theory_forward"})
# Fields that are round-off, compared to an absolute floor besides RTOL: a value that is zero in exact arithmetic
# comes out as its machine's rounding, ~1e-15 of the numbers around it, and macOS's and Windows' libraries round
# differently from the Linux the fixtures were written on (the nightly, from #689 step 3). By fixture, the field's key
# and its floor in the field's own unit, far below anything the page shows. The Rust tests keep their own rules.
FLOORS: dict[str, dict[str, float]] = {
    "gyroscope": {"mean_precession": 1e-9},  # rad/s: no gravity, no precession, against a 63 rad/s spin
    "live_duffing": {"energy": 1e-9},  # J: no noise put in, against the drive's 2 J
    "pendulum_views": {"at": 1e-12},  # m: an arrow at the pivot
    "torsional": {"residual": 1e-6, "share": 1e-9},  # N·m and a fraction, at a natural frequency's root
}
# Fixtures whose numbers come out of an iterative fit, good only to the fit's own convergence (~1e-6 relative): the
# rounding moves where it stops by about that much (Windows: a ζ 1.7e-6 off, the shapes' parts 1.4e-6), so they're
# compared to this RTOL instead.
LOOSE: dict[str, float] = {"rotor_swept_fit": 1e-4}
# Fixtures whose run takes a decision on a threshold (a ring's peak, a step's record, a fit's pick), which another
# platform's rounding can tip the other way, the run diverging from there: compared on Linux only, where they were
# written and where the Rust port checks itself against them (CI). Elsewhere the rest of the suite covers the page.
LINUX_ONLY: dict[str, str] = {
    "jeffcott_live": "the tapped overhung rotor's ring is measured at another peak (14.5 against 43.5 Hz)",
    "integration_views": "the exact update's error record stops at another step (34 against 39 points)",
    "rotor_fits": "LSCF's stable poles pick another column (2580 rpm, 5 % apart)",
}


def _readiness(page: str):
    path = Path(__file__).parent / "readiness" / f"{page}.py"
    spec = importlib.util.spec_from_file_location(f"golden_readiness_{page}", path)
    assert spec is not None and spec.loader is not None, path
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite(data: Any) -> Any:
    """`to_plain`'s output with each non-finite float a string JSON (and serde_json) can hold, and each finite one
    to 10 significant digits (far inside the tolerance; the fixtures half the size)."""
    if isinstance(data, float):
        if not math.isfinite(data):
            return "nan" if math.isnan(data) else ("inf" if data > 0 else "-inf")
        return float(f"{data:.10g}")
    if isinstance(data, list):
        return [finite(v) for v in data]
    if isinstance(data, dict):
        return {k: finite(v) for k, v in data.items()}
    return data


def plain(obj: Any) -> Any:
    return finite(to_plain(obj))


def record(live) -> dict:
    """A live model's record, every `EVERY`th row: its times and columns."""
    n = live.record.size
    return {"every": EVERY, "t": plain(live.record.t[:n:EVERY]), "columns": plain(live.record.y[:n:EVERY])}


# ------------------------------------------------------------------ the Single oscillator


def sdof() -> dict:
    from vib_tutorial.course import sdof_trials
    from vib_tutorial.view_models.live_mass import Drive, LiveMass, Params
    from vib_tutorial.view_models.sdof import SdofTrial

    views = _readiness("sdof")._sdof_views
    cases: dict[str, Any] = {}
    states = {"opening": SdofTrial("", ""), **{t.name: t for t in sdof_trials.TRIALS if t.name in SDOF_TRIALS}}
    assert len(states) == 1 + len(SDOF_TRIALS), "a trial renamed: name it again in SDOF_TRIALS"
    for name, state in states.items():
        cases[f"views, {name}"] = {"inputs": {"state": plain(state)}, "outputs": plain(list(views(state)))}

    params, stiffer, drive = Params(), Params(stiffness=800.0), Drive(on=True, amplitude=2.0, freq_hz=4.0)
    live = LiveMass(params)
    frame = 1 / 60
    live.hold(0.05)
    live.let_go()
    for _ in range(60):
        live.advance(frame)
    live.set_params(stiffer)
    for _ in range(60):
        live.advance(frame)
    live.set_drive(drive)
    for _ in range(120):
        live.advance(frame)
    cases["live run"] = {
        "inputs": {
            "params": plain(params),
            "steps": [
                {"hold": 0.05},
                "let_go",
                {"advance": frame, "frames": 60},
                {"set_params": plain(stiffer)},
                {"advance": frame, "frames": 60},
                {"set_drive": plain(drive)},
                {"advance": frame, "frames": 120},
            ],
        },
        "outputs": {**record(live), "edits": plain(live.edits)},
    }

    rough = Params(friction=1.5)  # stick-slip: the steps the friction's events split
    live = LiveMass(rough)
    live.hold(0.03)
    live.let_go()
    for _ in range(90):
        live.advance(frame)
    cases["live run, friction"] = {
        "inputs": {"params": plain(rough), "steps": [{"hold": 0.03}, "let_go", {"advance": frame, "frames": 90}]},
        "outputs": record(live),
    }

    k0, k1, tau = Matched().zener()
    arm = Params(stiffness=k0, damping=0.0, arm_stiffness=k1, arm_damping=k1 * tau)
    steps: list[Any] = [
        {"hold": 0.02},
        "let_go",
        {"advance": frame, "frames": 60},
        {"set_params": replace(arm, stiffness=1.5 * k0, mass=1.3)},  # the spring's change at the arm's stretch
        {"advance": frame, "frames": 60},
        {"set_params": Params(mass=0.8)},  # the arm taken away mid-swing
        {"advance": frame, "frames": 30},
        {"set_params": arm},  # and put back, relaxed
        {"set_drive": drive},
        {"advance": frame, "frames": 90},
    ]
    live = _run(LiveMass(arm), steps)
    cases["live run, Zener"] = {
        "inputs": {"params": plain(arm), "steps": plain(steps)},
        "outputs": {**record(live), "edits": plain(live.edits)},
    }
    cases["matched laws"] = {"inputs": {"oscillators": plain(LAWS_ON)}, "outputs": [_laws(m) for m in LAWS_ON]}
    cases.update(_sessions())
    cases["views, more"] = _more_views()
    return {"about": "the Single oscillator (sdof_page)", "cases": cases}


def _run(live, steps: list) -> Any:
    """A live mass taken through `steps` (as `sdof`'s cases spell them)."""
    for step in steps:
        if step == "let_go":
            live.let_go()
        elif "hold" in step:
            live.hold(step["hold"])
        elif "set_params" in step:
            live.set_params(step["set_params"])
        elif "set_drive" in step:
            live.set_drive(step["set_drive"])
        else:
            for _ in range(step["frames"]):
                live.advance(step["advance"])
    return live


def _sessions() -> dict:
    """Two scripted sessions, and the recorder's sweep and the oscillator they build on."""
    from vib_tutorial.core.damping_models import Model
    from vib_tutorial.core.sdof import Oscillator
    from vib_tutorial.view_models import recorder as rec
    from vib_tutorial.view_models import sdof as view
    from vib_tutorial.view_models.sdof import SdofTrial
    from vib_tutorial.view_models.sdof_session import SdofSession

    frame = 1 / 60
    cases: dict[str, Any] = {}
    zener = SdofTrial("", "", model=Model.ZENER, x0_mm=20.0)
    s = SdofSession()
    go = s.setup(zener)
    for _ in range(60):
        s.advance(frame)
    stiffer = replace(zener, stiffness=800.0)
    s.push(stiffer)
    s.handled()
    x = s.grab()
    s.pull(x + 0.005)
    s.let_go()
    for _ in range(30):
        s.advance(frame)
    cases["session, plucked"] = {
        "inputs": {"state": plain(zener), "changed": plain(stiffer), "frames": [60, 30], "pull": 0.005, "scrub": 0.5},
        "outputs": {
            "go": go,
            "handled_at": s.handled_at,
            "grabbed": x,
            "live": {**record(s.live), "edits": plain(s.live.edits)},
            "ghost": record(s.ghost),
            "scrub": plain(s.scrub(0.5, ghosted=True)),
        },
    }

    swept = SdofTrial("", "", model=Model.HYSTERETIC, drive=True, sweep=True, sweep_points=9, sweep_to=2.0)
    s = SdofSession()
    s.setup(swept)
    state = replace(swept, freq_hz=s.start_sweep(swept))
    s.push(state)
    looks = []
    for frame_no in range(6000):
        s.advance(frame)
        m = s.measure(view.key(state))
        if m is None:
            continue
        looks.append({"frame": frame_no, "next_hz": m.next_hz, "ended": m.ended})
        if m.ended:
            break
        state = replace(state, freq_hz=m.next_hz)
        s.push(state)
    assert looks and looks[-1]["ended"], "the sweep ended"
    cases["session, swept"] = {
        "inputs": {"state": plain(swept), "frame": frame},
        "outputs": {
            "looks": plain(looks),
            "points": plain([[p.freq_hz, p.response] for p in s.recorder.points]),
            "t": s.live.t,
        },
    }

    sweeps = [(5.0, 0.01, 15, 0.33, 3.0), (3.2, 0.2, 9, 3.0, 0.5), (8.0, 0.05, 5, 0.5, 2.0), (2.0, 0.0, 12, 0.9, 1.1)]
    cases["sweep_frequencies"] = {
        "inputs": {"calls": plain(sweeps)},
        "outputs": plain([list(rec.sweep_frequencies(*a)) for a in sweeps]),
    }
    oscillators = [Oscillator(), Oscillator(2.0, 900.0, 0.0), Oscillator(1.0, 400.0, 40.0), Oscillator(0.5, 50.0, 30.0)]
    t = np.linspace(0.0, 2.0, 41)

    def described(o: Oscillator) -> dict:
        from vib_tutorial.core.sdof import free_response, frequency_grid, receptance

        grid = frequency_grid(o, points=60)
        return {
            "natural_hz": o.natural_hz,
            "critical": o.critical,
            "zeta": o.zeta,
            "damped_hz": o.damped_hz,
            "time_constant": o.time_constant,
            "log_decrement": o.log_decrement,
            "poles": o.poles(),
            "peak_hz": o.peak_hz(),
            "half_power_hz": o.half_power_hz(),
            "grid": grid,
            "receptance": receptance(o, grid),
            "free_response": free_response(o, 0.01, -0.2, t),
        }

    cases["oscillators"] = {
        "inputs": {"oscillators": plain(oscillators), "t": plain(t)},
        "outputs": plain([described(o) for o in oscillators]),
    }
    return cases


def _more_views() -> dict:
    """What `native/models`' views are held to beyond the readiness views (see the module)."""
    from vib_tutorial.core.damping_models import Model
    from vib_tutorial.view_models import damping as laws
    from vib_tutorial.view_models import free_body as fb
    from vib_tutorial.view_models import sdof as v
    from vib_tutorial.view_models.grips import Grip, body_size
    from vib_tutorial.view_models.live_mass import UNBALANCE, LiveMass, energy_view, ring_down
    from vib_tutorial.view_models.recorder import Point
    from vib_tutorial.view_models.sdof import SdofTrial

    unbalanced = SdofTrial("", "", drive=True, kind=UNBALANCE, amplitude=0.002, freq_hz=2.5)
    zener = SdofTrial("", "", model=Model.ZENER, drive=True, freq_hz=3.5, damping_only=False)
    coulomb = SdofTrial("", "", model=Model.COULOMB, drive=True, freq_hz=2.0)
    freqs = (1.5, 2.6, 3.1, 3.3, 4.8)
    out: dict[str, Any] = {}
    for name, state in (("unbalanced", unbalanced), ("zener", zener), ("coulomb", coulomb)):
        from vib_tutorial.core.sdof import receptance

        pts = [Point(f, complex(receptance(v.oscillator(state), np.array([f]))[0]) * (1 + 0.05j), v.key(state))
               for f in freqs]  # fmt: skip
        out[name] = {
            "frf": v.frf_view(state, pts[1:], pts[:1], True),
            "turn": laws.turn(state, 0.37),
            "phasors": laws.phasors(state, 0.37),
        }
    t = np.linspace(0.0, 2.0, 800)
    x = 0.01 * np.exp(-0.5 * t) * np.cos(2 * np.pi * 3.2 * t)
    v_ = np.gradient(x, t)
    out["loop, spring in"] = laws.loop_view(zener, t, x, v_, 0.3 * np.sin(2 * np.pi * 3.5 * t), 1 / 3.5)
    out["decay, friction stuck"] = laws.decay_readout(coulomb, t, np.maximum(x, 0.002), True)
    out["ring_down"] = ring_down(t, x)
    live = LiveMass()
    live.hold(0.02)
    live.let_go()
    for _ in range(40):
        live.advance(1 / 60)
    n = live.record.size
    out["energy_view"] = {"record": record(live), "view": energy_view(live.record.t[:n], live.record.y[:n])}
    scale = fb.ArrowScale(1.5)
    out["free bodies"] = [
        fb.one_mass(400.0, 2.0, 0.01, -0.3, drive=1.5),
        fb.one_mass(400.0, 0.0, -0.004, 0.0, drive=0.5, friction=-1.2, hand=2.0),
        fb.one_mass(364.0, 0.0, 0.02, 0.1, arm=-1.7, ground=0.001, scale=scale, t=0.0),
    ]
    out["scale"] = [scale.update(t_, f) for t_, f in ((0.5, 3.0), (1.0, 12.0), (2.0, 4.0), (3.5, 4.0), (3.4, 1.0))]
    grip = Grip("damper", 0.05, 200.0, per=0.4, zero_below=0.06)
    out["grips"] = {
        "dragged": [grip.dragged(s0, d) for s0 in (0.0, 2.0, 150.0) for d in (-1.0, -0.1, 0.0, 0.3, 2.0)],
        "distance": [grip.distance(s0, val) for s0 in (0.0, 2.0) for val in (0.01, 1.0, 50.0)],
        "body_size": [body_size(m, 1.0) for m in (0.05, 0.5, 1.0, 8.0, 100.0)],
    }
    p = v.viscous(SdofTrial("", ""))
    held = complex(-1.0, 20.0)
    out["pole_drag"] = [list(v.pole_drag(p, x0, y0, hd, (60.0, 50.0)))
                        for x0, y0, hd in ((-3.0, 12.0, held), (-5.0, 0.5, held), (2.0, 0.4, complex(-8.0, 0.0)),
                                           (-0.01, 0.0, complex(-40.0, 0.2)))]  # fmt: skip
    return {"inputs": {"freqs": list(freqs)}, "outputs": plain(out)}


TEXT_VALUES = (
    0.0,
    2.5,
    -2.5,
    24.0,
    0.000123456,
    1.23456e-6,
    999.96,
    12345.0,
    -987654.3,
    1.5e9,
    2.0e10,
    0.0251,
    999.6e-6,
    1e-12,
    3.14159265,
    1234.5,
    0.5,
    -0.0004,
    7.0e-13,
    float("inf"),
    float("-inf"),
    float("nan"),
)


def text() -> dict:
    from vib_tutorial.view_models import text as tx

    rows = []
    for v in TEXT_VALUES:
        rows.append(
            {
                "value": v,
                "number": [tx.number(v, d) for d in (1, 2, 3, 4, 6)],
                "zeros": tx.number(v, 3, zeros=True),
                "plus": tx.number(v, 3, plus=True),
                "fmt": [tx.fmt(v, "m"), tx.fmt(v, "N", 4, "M", "µ"), tx.fmt(v, "Hz", 3, "", "", zeros=True)],
                "plain": tx.plain(v, "dB"),
                "fixed": [tx.fixed(v, d) for d in (0, 2, 5)] if math.isfinite(v) else [],
                "entry": tx.entry(v, 1e8),
            }
        )
    return {
        "about": "numbers as the pages print them (view_models/text.py)",
        "cases": {"table": {"inputs": {"values": plain(list(TEXT_VALUES))}, "outputs": plain(rows)}},
    }


def _laws(m) -> dict:
    """Each damping law on the matched oscillator `m`: what `native/models`' damping_models is held to."""
    from vib_tutorial.core.damping_models import MODELS, coulomb_stop

    omega = m.omega_n * np.geomspace(0.1, 10.0, 25)
    freqs = m.natural_hz * np.geomspace(0.2, 5.0, 24)  # an even count: not f_n itself, where friction's is infinite
    t = np.linspace(0.0, 3.0, 301)
    k0, k1, tau = m.zener()
    out: dict[str, Any] = {
        "c": m.c,
        "eta": m.eta,
        "friction": m.friction,
        "zener": [k0, k1, tau],
        "omega": omega,
        "freqs": freqs,
        "t": t,
        "coulomb_stop": list(coulomb_stop(m.stiffness, m.friction, 3.0 * m.amplitude)),
    }
    for model in MODELS:
        x, force, damping = m.loop(model, m.omega_n, points=60)
        out[model.value] = {
            "dynamic_stiffness": m.dynamic_stiffness(model, omega),
            "loss_factor": m.loss_factor(model, omega),
            "energy_per_cycle": m.energy_per_cycle(model, omega),
            "loop": {"x": x, "force": force, "damping": damping},
            "receptance": m.receptance(model, freqs, 1.5),
            "free_decay": m.free_decay(model, 2.0 * m.amplitude, t),
        }
    return plain(out)


# ------------------------------------------------------------------ the asymmetric shaft

SPEEDS_RPM = (100.0, 1000.0, 1580.0, 2500.0)  # not 0: see ARBITRARY


def asymmetric_shaft() -> dict:
    from vib_tutorial.core.rotor_modes import whirl_modes
    from vib_tutorial.core.rotor_stability import AsymmetryChart, growth_rate, stability_onset
    from vib_tutorial.course import stability_trials as st
    from vib_tutorial.view_models import stability as v
    from vib_tutorial.view_models.jeffcott import RPM
    from vib_tutorial.view_models.live_rotor import LiveRotor

    trial = next(t for t in st.TRIALS if t.name == "A shaft stiffer one way")
    system = trial.system()
    top = trial.top()
    given = {"trial": plain(trial)}
    cases: dict[str, Any] = {
        "views": {"inputs": given, "outputs": plain(list(_readiness("stability")._stability_views(trial)))}
    }

    frame = 1 / 60
    held = LiveRotor(system, 0.0)
    held.trip = st.TRIP
    held.set_speed(trial.running_rpm())
    for _ in range(180):
        held.advance(frame)
    cases["live run, held at the trial's speed"] = {
        "inputs": {**given, "trip": st.TRIP, "rpm": trial.running_rpm(), "advance": frame, "frames": 180},
        "outputs": record(held),
    }

    up = LiveRotor(system, 0.0)
    up.trip = st.TRIP
    up.watch_spectra()
    up.set_ramp(trial.ramp)
    up.set_speed(top)
    for _ in range(360):
        up.advance(frame)
    cases["run-up and its waterfall"] = {
        "inputs": {**given, "trip": st.TRIP, "ramp": trial.ramp, "rpm": top, "advance": frame, "frames": 360},
        "outputs": {**record(up), "waterfall": plain(v.waterfall(up, top, trial.log))},
    }

    rpm = np.linspace(0.0, top, 61)
    cases["growth_rate"] = {
        "inputs": {**given, "rpm": plain(rpm)},
        "outputs": plain(np.array([growth_rate(system, w / RPM) for w in rpm])),
    }
    onset = stability_onset(system, top / RPM)
    cases["stability_onset"] = {"inputs": {**given, "omega_max": top / RPM}, "outputs": plain(onset)}
    for speed in SPEEDS_RPM:
        cases[f"whirl_modes at {speed:g} rpm"] = {
            "inputs": {**given, "omega": speed / RPM},
            "outputs": plain(whirl_modes(system, speed / RPM)),
        }
    # The rotating frame's matrices, for a port that builds A_r(Ω) from them (native/models' cargo test): this
    # rotor's damping and stiffness don't change with the speed (no oil film), so M, C, K(φ = 0), H (K + ΩH) and G
    # are all it takes, with J turning each plane pair
    from vib_tutorial.core.rotor_modes import _turn, rotating_state_matrix

    M, _, G, _ = system._matrices
    K0 = system.stiffness_at(0.0, 0.0)
    assert np.array_equal(system.damping(1.0), system.damping(0.0)), "a film: C would change with the speed"
    cases["rotating frame"] = {
        "inputs": {
            **given,
            "M": plain(M),
            "C": plain(system.damping(0.0)),
            "K": plain(K0),
            "H": plain(system.stiffness_at(1.0, 0.0) - K0),
            "G": plain(G),
            "J": plain(_turn(system)),
            "omega": 1580.0 / RPM,
        },
        "outputs": {"A": plain(rotating_state_matrix(system, 1580.0 / RPM))},
    }
    chart = AsymmetryChart(system, top / RPM, n_deltas=11, n_speeds=31).run()
    cases["AsymmetryChart"] = {
        "inputs": {**given, "omega_max": top / RPM, "delta_max": 0.5, "n_deltas": 11, "n_speeds": 31},
        "outputs": {
            "asymmetries": plain(chart.asymmetries),
            "omegas": plain(chart.omegas),
            "growth": plain(chart.growth),
            "soft": plain(chart.soft),
            "stiff": plain(chart.stiff),
        },
    }
    return {"about": "Rotor stability's asymmetric shaft (stability_page, 'A shaft stiffer one way')", "cases": cases}


ROTOR_SPEEDS = (0.0, 200.0, 500.0)  # rad/s: the speed-dependent matrices at these
ROTOR_RPM = (100.0, 1000.0, 2500.0)  # whirl modes at these (not 0: see ARBITRARY)


def _rotor_systems() -> dict:
    """The rotors Rotor stability offers, and variants that reach what they don't: a seal, internal damping, an
    overhung disk on anisotropic, cross-coupled supports under gravity, oil films carrying weight."""
    from vib_tutorial.core.fluid_bearing import JournalBearing
    from vib_tutorial.core.rotor import Bearing, Seal
    from vib_tutorial.course import stability_trials as st

    systems = {name: st._preset(name).system for name in st.PRESETS}
    base = systems[st.CLASSIC]
    systems["internal damping"] = base.with_(internal_damping=50.0)
    systems["a swirling seal"] = base.with_(seal=Seal(k=1e3, c=100.0, kxy=500.0, swirl=0.5))
    skew = Bearing(kx=4e4, ky=6e4, cx=80.0, cy=120.0, kxy=2e3, kyx=-1e3, cxy=5.0, cyx=-3.0, swirl=0.3, mass=0.2)
    systems["overhung, anisotropic, under gravity"] = base.with_(position=1.3, bearing_b=skew, gravity=9.81)
    journal = Bearing(film=JournalBearing())
    systems["oil films under gravity"] = base.with_(bearing_a=journal, bearing_b=journal, gravity=9.81)
    systems["asymmetric, damped inside, at an angle"] = systems[st.ASYMMETRIC].with_(
        internal_damping=20.0, asymmetry_angle=0.4
    )
    return systems


def rotor_model() -> dict:
    from vib_tutorial.core.rotor_modes import campbell, gravity_response, whirl_modes
    from vib_tutorial.core.rotor_stability import stability_onset
    from vib_tutorial.course import stability_trials as st
    from vib_tutorial.view_models.jeffcott import RPM

    cases: dict[str, Any] = {}
    for name, s in _rotor_systems().items():
        given = {"system": plain(s)}
        M, C, G, K = s.matrices()
        top = 4000.0 / RPM
        out: dict[str, Any] = {
            "M": plain(M),
            "C": plain(C),
            "G": plain(G),
            "K": plain(K),
            "H": plain(s.circulatory()),
            "shaft_stiffness": plain(s.shaft_stiffness()),
            "bearing_loads": plain(list(s.bearing_loads)),
            "stiffness": plain([s.stiffness(w) for w in ROTOR_SPEEDS]),
            "damping": plain([s.damping(w) for w in ROTOR_SPEEDS]),
            "stiffness_at": plain(s.stiffness_at(300.0, 0.7)),
            "state_matrix": plain(s.state_matrix(300.0)),
            "gravity_load": plain([s.gravity_load(w) for w in ROTOR_SPEEDS]),
            "static_deflection": plain([s.static_deflection(w) for w in ROTOR_SPEEDS]),
            "rest_deflection": plain(s.rest_deflection(0.3)),
            "shape_matrix": plain(s.shape_matrix(np.linspace(*s.extent, 7))),
            "stability_onset": plain(stability_onset(s, top)),
        }
        if s.periodic:  # the sag is the mean's real part (its imaginary part round-off, machine to machine)
            q0, q2 = gravity_response(s, np.array([150.0]))
            out["gravity_response"] = {"q0": plain(q0[0].real), "q2": plain(q2[0])}
        c = campbell(s, top, 21, 8)
        out["campbell"] = {
            "freq_hz": plain(c.freq_hz),
            "zeta": plain(c.zeta),
            # an asymmetric shaft's whirl at standstill is arbitrary (see ARBITRARY), and oil films' rests on
            # round-off (see below): from the second speed on
            "whirl": plain(c.whirl[1:] if s.periodic or s.films else c.whirl),
            # a round rotor's forward and backward whirls cross 1X at one speed, in either order by machine:
            # sorted by speed (to 9 digits), then whirl
            "criticals": plain(sorted(c.criticals, key=lambda x: (float(f"{x[0]:.9g}"), x[1]))),
        }
        out["whirl_modes"] = [plain(whirl_modes(s, rpm / RPM)) for rpm in ROTOR_RPM]
        # A round rotor's pairs at rest, circularized: backward first. Not on oil films, whose pairs at rest are
        # split by a hair (1e-8): their whirl in the pair's span then rests on the eigenvectors' round-off.
        if not s.periodic and not s.films:
            out["whirl_modes at rest"] = plain(whirl_modes(s, 0.0))
        cases[name] = {"inputs": {**given, "omega_max": top, "speeds": list(ROTOR_SPEEDS)}, "outputs": out}
    presets = [st._preset(n) for n in st.PRESETS]
    cases["presets"] = {
        "inputs": {},
        "outputs": [{"name": p.name, "top_rpm": p.top_rpm, "target_rpm": p.target_rpm} for p in presets],
    }
    return {"about": "Rotor stability's rotors (core/rotor.py, rotor_modes, rotor_stability)", "cases": cases}


def _jeffcott_systems() -> dict:
    """The rotors the Jeffcott rotor page offers, and variants that reach what they don't: the disk's skew and
    balance weights (on the disk, at an offset on it, along the shaft), a lumped shaft, a disk overhung past A on
    a shaft with mass, gravity and internal damping on a shaft with mass."""
    from vib_tutorial.core.rotor import STEEL, PlaneWeight
    from vib_tutorial.course import jeffcott_trials as jt

    out = {name: jt._preset(name).system for name in jt.PRESETS}
    classic, long = out[jt.CLASSIC], out[jt.LONG]
    out["weights and skew"] = classic.with_(
        position=0.3,
        skew=math.radians(0.05),
        skew_angle=1.0,
        weights=(5e-6 * cmath.exp(2j),),
        plane_weights=(
            PlaneWeight(0.05, 4e-6j),
            PlaneWeight(0.17, 3e-6 + 1e-6j, disc=True),
            PlaneWeight(0.45, -2e-6 + 0j),
        ),
    )
    out["lumped shaft"] = long.with_(lumped=True, elements=5)
    out["overhung past A, with its mass"] = classic.with_(position=-0.2, density=STEEL, elements=6, gravity=9.81)
    out["long shaft under gravity"] = long.with_(gravity=9.81, internal_damping=5.0)
    return out


JEFFCOTT_RPM = (0.0, 1000.0, 3000.0)  # whirl modes at these


def _whirl_kept(modes: dict) -> dict:
    """Whirl modes with their whirl ratios (in [-1, 1]) kept to 1e-9: a straight-line mode's (anisotropic
    supports at rest) is round-off, machine to machine."""
    return {**modes, "whirl": plain(np.round(np.array(modes["whirl"], dtype=float), 9) + 0.0)}


JEFFCOTT_LOADS = ((100.0, 0.0), (300.0, 50.0))  # (Ω, Ω') the 1X load at these


def jeffcott_model() -> dict:
    from vib_tutorial.core.rotor import PlaneWeight
    from vib_tutorial.core.rotor_balance import corrections, influence, influence_matrix
    from vib_tutorial.core.rotor_modes import campbell, synchronous_response, whirl_modes
    from vib_tutorial.core.rotor_sweep import DIRECTIONS, phase_degrees, probe, steady_vectors
    from vib_tutorial.course import jeffcott_trials as jt
    from vib_tutorial.view_models.jeffcott import RPM

    cases: dict[str, Any] = {}
    for name, s in _jeffcott_systems().items():
        M, C, G, K = s.matrices()
        top = 6000.0 / RPM
        sweep = np.linspace(top / 40, top, 40)  # not from rest: a zero reading's phase is ±0's, machine to machine
        vectors = steady_vectors(s, sweep)
        reads = {d: [plain(probe(vectors[:, k], d)) for k in range(4)] for d in DIRECTIONS}
        phases = {d: [plain(phase_degrees(probe(vectors[:, k], d))) for k in range(4)] for d in DIRECTIONS}
        c = campbell(s, top, 21, 8)
        out: dict[str, Any] = {
            "n_dof": s.n_dof,
            "fixed_interface_freqs": plain(s.fixed_interface_freqs),
            "M": plain(M),
            "C": plain(C),
            "G": plain(G),
            "K": plain(K),
            "H": plain(s.circulatory()),
            "shaft_stiffness": plain(s.shaft_stiffness()),
            "plane_mass": plain(s.plane_mass()),
            "mass_unbalance": plain(s.mass_unbalance),
            "couple_unbalance": plain(s.couple_unbalance),
            "rotating_load": [plain(s.rotating_load(w, a)) for w, a in JEFFCOTT_LOADS],
            "shape_matrix": plain(s.shape_matrix(np.linspace(*s.extent, 9))),
            "bearing_loads": plain(list(s.bearing_loads)),
            "gravity_load": plain(s.gravity_load(0.0)),
            "static_deflection": plain(s.static_deflection(0.0)),
            "state_matrix": plain(s.state_matrix(300.0)),
            "campbell": {
                "freq_hz": plain(c.freq_hz),
                "zeta": plain(c.zeta),
                "whirl": plain(np.round(c.whirl, 9) + 0.0),
                # a round rotor's forward and backward whirls cross 1X at one speed, in either order by machine
                "criticals": plain(sorted(c.criticals, key=lambda x: (float(f"{x[0]:.9g}"), x[1]))),
            },
            "whirl_modes": [_whirl_kept(plain(whirl_modes(s, rpm / RPM))) for rpm in JEFFCOTT_RPM],
            "synchronous_response": plain(synchronous_response(s, sweep[::6])),
            "probes": reads,
            "phases": phases,
        }
        cases[name] = {"inputs": {"system": plain(s), "omega_max": top, "sweep": plain(sweep)}, "outputs": out}

    # Single-plane: the classic rotor at 1200 rpm, read at the disk in x and y, a trial weight on it.
    w = np.array([1200.0 / RPM])
    s = jt._preset(jt.CLASSIC).system.with_(unbalance=35e-6, unbalance_angle=math.radians(130.0))
    trial = 10e-6 * cmath.exp(0.5j)
    found = steady_vectors(s, w)[0, 1]
    run = steady_vectors(s.with_(weights=(trial,)), w)[0, 1]
    alpha = np.array([[influence(found[k], run[k], trial)] for k in range(2)])
    single = {
        "found": plain(found),
        "run": plain(run),
        "trial": plain(trial),
        "alpha": plain(alpha),
        "correction": plain(corrections(found, alpha)),
    }
    # Two planes: the off-center disk, skewed, read at both bearings in x and y, a trial weight in each plane.
    s2 = jt._preset(jt.OFF_CENTER).system.with_(
        unbalance=20e-6, unbalance_angle=math.radians(60.0), skew=math.radians(0.05)
    )
    planes = [z * s2.length for z in jt.TWO_PLANES]
    trials = np.array([8e-6 * cmath.exp(1j), 6e-6 * cmath.exp(-2j)])

    def read(system) -> np.ndarray:
        v = steady_vectors(system, w)[0]
        return np.array([v[0, 0], v[0, 1], v[3, 0], v[3, 1]])

    found2 = read(s2)
    runs = np.array([read(s2.with_(plane_weights=(PlaneWeight(z, t),))) for z, t in zip(planes, trials)])
    alpha2 = influence_matrix(found2, runs, trials)
    two = {
        "found": plain(found2),
        "runs": plain(runs),
        "trials": plain(trials),
        "planes": plain(planes),
        "alpha": plain(alpha2),
        "corrections": plain(corrections(found2, alpha2)),
    }
    presets = [jt._preset(n) for n in jt.PRESETS]
    cases["presets"] = {
        "inputs": {},
        "outputs": [{"name": p.name, "top_rpm": p.top_rpm, "target_rpm": p.target_rpm} for p in presets],
    }
    cases["balancing"] = {"inputs": {"rpm": 1200.0}, "outputs": {"single": single, "two": two}}
    return {
        "about": "the Jeffcott rotor page's rotors (core/rotor.py, rotor_modes, rotor_sweep, rotor_balance)",
        "cases": cases,
    }


def _live(system, rpm: float, script: list, ramp: float = 500.0, trip: float | None = None) -> dict:
    """A live rotor run by `script` (frames of 1/60 s, or ("tap",), ("hand", f), ("speed", rpm), ("system", s)):
    its record every `EVERY`th row, its decays, whether it tripped, and its waterfall's last blocks."""
    from vib_tutorial.view_models.live_rotor import LiveRotor

    live = LiveRotor(system, 0.0)
    live.trip = trip
    live.watch_spectra()
    live.set_ramp(ramp)
    live.set_speed(rpm)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "tap":
            live.tap()
        elif step[0] == "hand":
            live.hand(step[1])
        elif step[0] == "speed":
            live.set_speed(step[1])
        elif step[0] == "system":
            live.set_system(step[1])
    wf = live.waterfall
    assert wf is not None
    n = live.record.size
    every = 4 * EVERY  # 28 columns a row: the fixture kept under a megabyte
    return {
        "every": every,
        "t": plain(live.record.t[:n:every]),
        "columns": plain(live.record.y[:n:every]),
        "decays": plain(live.decays),
        "stale": [s.stale for s in live.sweeps],
        "tripped": live.tripped,
        "edits": plain(live.edits),
        "waterfall": {
            "freqs": plain(wf.freqs),
            "blocks": [
                {"t": b.t, "omega": b.omega, "rise": b.rise, "amps": plain(b.amps[0].astype(float))}
                for b in wf.blocks[-3:]
            ],
            "count": len(wf.blocks),
        },
    }


def _live_scripts() -> dict:
    """Runs reaching each of the simulator's paths: linear (and a box changed while ringing), a seal's swirl
    growing, the asymmetric shaft (split steps, gravity's sag through a ramp, the trip), a partial and a full rub
    (the ring's Newton), oil whirl (the films' whole force), and the hand."""
    from vib_tutorial.core.rotor import Seal
    from vib_tutorial.course import stability_trials as st

    presets = {name: st._preset(name).system for name in st.PRESETS}
    classic = presets[st.CLASSIC]
    return {
        "classic: tapped at 1000 rpm, a box changed": (
            classic.with_(internal_damping=50.0),
            1000.0,
            [150, ("tap",), 70, ("system", classic), 60],
            500.0,
            None,
        ),
        "a swirling seal past its onset": (
            classic.with_(seal=Seal(c=100.0, swirl=0.5)),
            4000.0,
            [240, ("tap",), 90],
            2000.0,
            None,
        ),
        "asymmetric: through the band to the trip": (presets[st.ASYMMETRIC], 1580.0, [480], 500.0, st.TRIP),
        "asymmetric: run up, tapped": (presets[st.ASYMMETRIC], 3000.0, [60, ("tap",), 70], 500.0, None),
        # bouncing on the ring amplifies round-off (SciPy's FOH against the port's): kept to 2 s
        "partial rub": (presets[st.PARTIAL_RUB], 4400.0, [120], 4000.0, None),
        "full rub": (presets[st.FULL_RUB], 2000.0, [130], 1000.0, None),
        "oil whirl": (presets[st.OIL_WHIRL], 3500.0, [100], 3000.0, None),
        "pushed by hand, let go": (classic, 600.0, [60, ("hand", 2.0 - 1.0j), 20, ("hand", 0j), 70], 500.0, None),
    }


def rotor_live() -> dict:
    cases = {}
    for name, (system, rpm, script, ramp, trip) in _live_scripts().items():
        steps = [s if isinstance(s, int) else [s[0], *(plain(x) for x in s[1:])] for s in script]
        cases[name] = {
            "inputs": {"system": plain(system), "rpm": rpm, "script": steps, "ramp": ramp, "trip": trip},
            "outputs": _live(system, rpm, script, ramp, trip),
        }
    return {
        "about": "Rotor stability's live rotor (view_models/live_rotor.py, core/rotor_simulator.py)",
        "cases": cases,
    }


def _fault_systems() -> dict:
    """Machinery diagnostics' shaft faults (`live_machine.shaft_system`) and variants reaching what they don't: a
    crack off the disk at an angle on a shaft with mass, one held open on an asymmetric shaft, one with no weight
    to open it, and one on anisotropic supports."""
    from vib_tutorial.core.rotor import Bearing, Crack
    from vib_tutorial.view_models.live_machine import ShaftFault, shaft_system

    cracked = shaft_system(ShaftFault.CRACK)
    return {
        "cracked machine": cracked,
        "crack off the disk, at an angle, with mass": cracked.with_(
            density=7800.0, elements=8, crack=Crack(position=0.3, depth=0.25, angle=0.7)
        ),
        "crack held open, asymmetric": cracked.with_(
            asymmetry=0.1, asymmetry_angle=0.3, crack=Crack(position=0.6, depth=0.3, breathing=False)
        ),
        "crack with no weight on it": cracked.with_(gravity=0.0),
        "crack on anisotropic supports": cracked.with_(bearing_b=Bearing(kx=4e4, ky=6e4, cx=80.0, cy=120.0)),
        "Newkirk ring": shaft_system(ShaftFault.RUB),
        "hot journal": shaft_system(ShaftFault.MORTON),
    }


def rotor_faults() -> dict:
    """`core/rotor.py`'s crack (its compliance by depth, the hinge, where the weight opens it, the turning
    stiffness's harmonics, the sag by harmonic balance, each axis's round shaft), the bows' load, and the live
    runs Machinery diagnostics makes of its shaft faults: a cracked run-up, Newkirk's rub and Morton's journal
    (`core/rotor_simulator.py`'s split steps over the crack's harmonics and its thermal bows)."""
    from vib_tutorial.core.rotor import crack_compliance
    from vib_tutorial.core.rotor_modes import gravity_response, harmonic_orders
    from vib_tutorial.view_models.live_machine import ShaftFault, shaft_system

    cases: dict[str, Any] = {}
    depths = [0.0, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    cases["compliance"] = {"inputs": {"depths": depths}, "outputs": plain([crack_compliance(d) for d in depths])}
    for name, s in _fault_systems().items():
        out: dict[str, Any] = {
            "crack_sign": s.crack_sign,
            "crack_opening": s.crack_opening,
            "crack_compliances": plain(list(s.crack_compliances)),
            "crack_open": plain(s.crack_open(np.array([0.0, 1.0, 2.5, 4.0]))),
            "periodic": s.periodic,
            "spacing": s.spacing,
            "rotating_frame": s.rotating_frame,
            "nodes": plain(s.nodes),
            "K": plain(s.matrices()[3]),
            "harmonics": {str(k): plain(e) for k, e in s._periodic_terms[1].items()},
            "stiffness_at": plain(s.stiffness_at(300.0, 0.7)),
            "rest_deflection": plain(s.rest_deflection(0.3)),
            "static_deflection": plain([s.static_deflection(w) for w in ROTOR_SPEEDS]),
            "orders": {str(odd): plain(harmonic_orders(s, odd)) for odd in (None, True, False)},
            "bow_shape": plain(s.bow_shape()),
            "bow_load": plain(s.bow_load),
            "axis K": [plain(s.axis_system(stiff).matrices()[3]) for stiff in (False, True)],
        }
        if s.periodic and s.gravity:
            q0, q2 = gravity_response(s, np.array([150.0]))
            out["gravity_response"] = {"q0": plain(q0[0].real), "q2": plain(q2[0])}
        cases[name] = {"inputs": {"system": plain(s), "speeds": list(ROTOR_SPEEDS)}, "outputs": out}
    runs = {
        # through half the critical (1584 rpm), where the crack's 2X peaks
        "cracked run-up": (shaft_system(ShaftFault.CRACK), 1100.0, [150, ("tap",), 60], 500.0),
        "Newkirk at 1300 rpm": (shaft_system(ShaftFault.RUB), 1300.0, [300], 1000.0),
        "hot journal at 1450 rpm": (shaft_system(ShaftFault.MORTON), 1450.0, [300], 1000.0),
    }
    for name, (system, rpm, script, ramp) in runs.items():
        steps = [x if isinstance(x, int) else [x[0], *(plain(v) for v in x[1:])] for x in script]
        out = _live(system, rpm, script, ramp)
        out["bows"] = _fault_bows(system, rpm, script, ramp)
        cases[name] = {
            "inputs": {"system": plain(system), "rpm": rpm, "script": steps, "ramp": ramp, "trip": None},
            "outputs": out,
        }
    return {"about": "Machinery diagnostics' shaft faults (core/rotor.py, rotor_simulator)", "cases": cases}


def _fault_bows(system, rpm: float, script: list, ramp: float) -> dict:
    """The same run as `_live`'s, its simulator's thermal and film bows after each frame of the script."""
    from vib_tutorial.view_models.live_rotor import LiveRotor

    live = LiveRotor(system, 0.0)
    live.set_ramp(ramp)
    live.set_speed(rpm)
    bows = []
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
                bows.append(live.sim.thermal_bow + live.sim.film_bow)
        elif step[0] == "tap":
            live.tap()
    return plain(np.array(bows[::10]))


class _Replay:
    """The casing stepper's draws, a sequence the Rust replays (`tests/diagnostics.rs`): the kth uniform the
    fractional part of k φ⁻¹, the kth normal √2 sin(1.3 k + 0.4)."""

    def __init__(self) -> None:
        self.u = 0
        self.n = 0

    def uniform(self, low: float = 0.0, high: float = 1.0) -> float:
        self.u += 1
        return low + (high - low) * ((self.u * 0.6180339887498949) % 1.0)

    def standard_normal(self, size: int | None = None):
        if size is None:
            self.n += 1
            return math.sqrt(2) * math.sin(1.3 * self.n + 0.4)
        k = self.n + 1 + np.arange(size)
        self.n += size
        return math.sqrt(2) * np.sin(1.3 * k + 0.4)


DIAG_CHUNK = 37  # shaft samples a feed, 1 ms apart


def _diag_signal(n: int, fs: float) -> np.ndarray:
    """A record to read: a 1 kHz tone swelling at 30 Hz, a 4.1 kHz one, a spike every 683 samples and a ripple
    (`tests/diagnostics.rs` builds the same)."""
    k = np.arange(n)
    t = k / fs
    x = np.cos(2 * np.pi * 1000 * t) * (1 + 0.5 * np.cos(2 * np.pi * 30 * t))
    x += 0.3 * np.sin(2 * np.pi * 4100 * t + 0.2) + 0.1 * np.sin(1.3 * k + 0.4) ** 3
    x[::683] += 2.0
    return x


def _diag_record() -> Any:
    """A run-up's record at RUN_FS: 5 to 20 Hz over 3 s, orders 3 and 27 and a 60 Hz tone (`tests/diagnostics.rs`
    builds the same)."""
    from vib_tutorial.core.diagnostics import RUN_FS, RunRecord

    t = np.arange(round(3 * RUN_FS)) / RUN_FS
    theta = 2 * np.pi * (5 * t + 2.5 * t * t)
    x = np.cos(3 * theta) + 0.5 * np.cos(27 * theta + 0.3) + 0.2 * np.sin(2 * np.pi * 60 * t)
    return RunRecord(t, x, theta, 5 + 5 * t, RUN_FS)


def _casing_run(casing, w0: float, alpha: float, chunks: int, events: dict) -> dict:
    """A casing stepper fed a shaft turning at w0 + alpha t (rad/s), `chunks` feeds of DIAG_CHUNK samples; before
    a feed its events: a knock, or a new casing (set at the shaft's angle then)."""
    from vib_tutorial.core.diagnostics import CasingStepper

    st = CasingStepper(casing)
    st.rng = _Replay()  # type: ignore[assignment]
    st._next = st.rng.uniform(0.0, 1.0)
    parts: dict[str, list] = {"t": [], "x": [], "theta": [], "speed": [], "impacts": []}
    last = 0.0
    for c in range(chunks):
        for ev in events.get(c, []):
            if ev == "knock":
                st.knock()
            else:
                st.set_casing(ev, last)
        t = (c * DIAG_CHUNK + 1 + np.arange(DIAG_CHUNK)) * 1e-3
        phase = w0 * t + alpha * t * t / 2
        s = st.feed(t, phase, w0 + alpha * t)
        for key in parts:
            parts[key].append(getattr(s, key))
        last = float(phase[-1])
    out = {key: np.concatenate(v) for key, v in parts.items()}
    return {
        "samples": out["t"].size,
        "t_ends": plain([out["t"][0], out["t"][-1]]),
        "x": plain(out["x"]),
        "theta": plain(out["theta"][::16]),
        "speed": plain(out["speed"][::16]),
        "impacts": plain(out["impacts"]),
        "next": st._next,
    }


def diagnostics() -> dict:
    """`core/diagnostics.py`, Machinery diagnostics' casing: the bearing's defect frequencies, the gear's
    modulation, the casing's filters and steady 1X/2X, a record's spectra, envelope, cepstrum and kurtosis, a
    run-up's order and frequency maps, the casing stepper's live runs (its draws replayed, `_Replay`) and the
    decimator."""
    from vib_tutorial.core import diagnostics as d

    cases: dict[str, Any] = {}
    thetas = [0.0, 0.05, 1.0, 3.0, 6.2, -0.1, 12.6]
    speeds = [5.0, 20.0, 40.0, 60.0]
    cases["bearing"] = {"outputs": {str(deg): d.Bearing(contact_deg=deg).frequencies(30.0) for deg in (0.0, 15.0)}}
    cases["casing"] = {
        "inputs": {"thetas": thetas, "speeds": speeds},
        "outputs": {
            "gear": {g.name: plain(d.gear_modulation(d.Casing(gear=g), np.array(thetas))) for g in d.GearFault},
            "ratios": {
                b.name: [d.Casing(bearing_fault=b).defect_ratio(), d.Casing(bearing_fault=b).modulation_ratio()]
                for b in d.BearingFault
            },
            "steady": [plain(d.Casing().steady(order, np.array(speeds))) for order in (1, 2)],
            "mesh": plain(d.Casing().mesh(29.95)),
            "ring": plain(d.ring_filter(3000.0, 0.05, d.FS)),
            "mode": plain(d.mode_filter(40.0, 0.03, d.FS)),
        },
    }
    x = _diag_signal(20480, d.FS)
    block = 4096
    q, c = d.cepstrum(x, d.FS, block)
    amp = d.amplitude_spectrum(x, d.FS, block)
    cases["signal"] = {
        "inputs": {"n": 20480, "block": block, "envelope band": [800.0, 1200.0], "band": [3000.0, 5000.0]},
        "outputs": {
            "amplitude": plain(amp.amplitude),
            "envelope": plain(d.envelope(x, d.FS, (800.0, 1200.0))[::20]),
            "envelope spectrum": plain(d.envelope_spectrum(x, d.FS, (800.0, 1200.0), block).amplitude),
            "cepstrum": plain([q[-1], *c]),
            "kurtosis": d.kurtosis(x),
            "band pass": plain(d.band_pass(x, d.FS, (3000.0, 5000.0))[::20]),
            "lines": plain([d.line_amplitude(amp.freqs, amp.amplitude, f) for f in (1000.0, 1030.0, 4100.0, 2.5)]),
            "sidebands": plain(d.sidebands(amp.freqs, amp.amplitude, 1000.0, 30.0, 3)[1]),
        },
    }
    rec = _diag_record()
    angles, y = d.resample_by_angle(rec)
    om, fm = d.order_map(rec), d.frequency_map(rec)
    cases["run-up"] = {
        "outputs": {
            "angles": [angles.size, angles[-1]],
            "resampled": plain(y[::4]),
            "order map": {"speed": plain(om.speed), "axis": plain(om.axis), "amplitude": plain(om.amplitude)},
            "frequency map": {"speed": plain(fm.speed), "axis": plain(fm.axis), "amplitude": plain(fm.amplitude)},
            "tracks": [plain(d.order_track(om, k)) for k in (3.0, 27.0)],
        }
    }
    outer = d.Casing(bearing_fault=d.BearingFault.OUTER)
    inner = d.Casing(bearing_fault=d.BearingFault.INNER, gear=d.GearFault.ECCENTRIC)
    ball = d.Casing(bearing_fault=d.BearingFault.BALL, gear=d.GearFault.CRACK)
    changed = replace(ball, resonance=2500.0, mode=35.0, bearing_fault=d.BearingFault.OUTER)
    runs = {
        "outer race at 30 Hz": (outer, 2 * np.pi * 30, 0.0, 4, {}),
        "inner race, eccentric pinion, ramping": (inner, 2 * np.pi * 10, 2 * np.pi * 100, 4, {2: ["knock"]}),
        "ball, cracked tooth, changed": (ball, 2 * np.pi * 25, 0.0, 5, {2: [changed], 3: ["knock", "knock"]}),
    }
    for name, (casing, w0, alpha, chunks, events) in runs.items():
        cases[name] = {
            "inputs": {
                "casing": plain(casing),
                "w0": w0,
                "alpha": alpha,
                "chunks": chunks,
                "events": {str(k): [e if e == "knock" else plain(e) for e in v] for k, v in events.items()},
            },
            "outputs": _casing_run(casing, w0, alpha, chunks, events),
        }
    dec = d.Decimator()
    pieces = (1000, 1517, 3, 20480 - 2520)
    keep, values, at = [], [], 0
    for n in pieces:
        k, v = dec.feed(x[at : at + n])
        keep.extend(at + k)
        values.extend(v)
        at += n
    cases["decimator"] = {
        "inputs": {"pieces": list(pieces)},
        "outputs": {"keep": plain(np.array(keep)), "values": plain(values)},
    }
    return cases


def _machine(fault, casing, rpm: float, script: list) -> dict:
    """A live machine run by `script` (frames of 1/60 s, or ("knock",), ("casing", c), ("shaft", f), ("run-up",
    rpm, s), ("queue", rpm, s)), its casing's draws replayed (`_Replay`): what the page reads from it at the end."""
    from vib_tutorial.view_models.live_machine import LiveMachine

    m = LiveMachine(fault, casing, rpm)
    m.stepper.rng = _Replay()  # type: ignore[assignment]
    m.stepper._next = m.stepper.rng.uniform(0.0, 1.0)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                m.advance(1 / 60)
        elif step[0] == "knock":
            m.knock()
        elif step[0] == "casing":
            m.set_casing(step[1])
        elif step[0] == "shaft":
            m.set_shaft(step[1])
        elif step[0] == "run-up":
            m.run_up(step[1], step[2])
        elif step[0] == "queue":
            m.queue_run_up(step[1], step[2])
    t, x = m.recent()
    rec = m.run_record()
    spec = m.spectrum()
    trends = {d: m.trend(d) for d in ("x", "y", "forward")}
    ot, ox, oy = m.orbit(0.5)
    return {
        "t": m.t,
        "rpm": m.rpm,
        "changed_at": m.changed_at,
        "edits": plain(m.edits),
        "knocks": plain(m.knocks),
        "impacts": plain(m.impacts),
        "recent": {"n": t.size, "t0": t[0] if t.size else None, "x": plain(x[::13])},
        "spectrum": None if spec is None else plain(spec.amplitude[:600]),
        "kurtosis": [m.kurtosis(), m.kurtosis((2000.0, 4000.0))],
        "run": {"n": rec.t.size, "t": plain(rec.t[::8]), "x": plain(rec.x[::8]), "speed": plain(rec.speed[::8])},
        "trend": {d: {"t": plain(a), "rpm": plain(b), "one": plain(c)} for d, (a, b, c) in trends.items()},
        "orbit": {"t": plain(ot[::10]), "x": plain(ox[::10]), "y": plain(oy[::10])},
        "angles": [m.cage_angle(), m.defect_angle()],
    }


def live_machine() -> dict:
    """`view_models/live_machine.py`: the machine run live, its casing's draws replayed. A bearing's defect
    knocked, changed and run up; a cracked shaft turned to a rubbing one."""
    from vib_tutorial.core.diagnostics import BearingFault, Casing, GearFault
    from vib_tutorial.view_models.live_machine import ShaftFault

    outer = Casing(bearing_fault=BearingFault.OUTER)
    inner = Casing(bearing_fault=BearingFault.INNER, gear=GearFault.ECCENTRIC)
    ball = Casing(bearing_fault=BearingFault.BALL, gear=GearFault.CRACK)
    runs = {
        "a defect knocked, changed and run up": (
            ShaftFault.NONE,
            outer,
            900.0,
            [60, ("knock",), 30, ("casing", inner), 40, ("queue", 1500.0, 1.0), 90],
        ),
        "a crack, then a rub": (
            ShaftFault.CRACK,
            ball,
            1300.0,
            [100, ("run-up", 1100.0, 0.5), 20, ("shaft", ShaftFault.RUB), 60],
        ),
    }
    cases: dict[str, Any] = {}
    for name, (fault, casing, rpm, script) in runs.items():
        steps = [
            s if isinstance(s, int) else [s[0], *(plain(v) if not isinstance(v, Enum) else v.name for v in s[1:])]
            for s in script
        ]
        cases[name] = {
            "inputs": {"fault": fault.name, "casing": plain(casing), "rpm": rpm, "script": steps},
            "outputs": _machine(fault, casing, rpm, script),
        }
    return cases


DIAG_FRAMES = 180  # frames each trial runs before its panels are read


def _diag_map(m) -> Any:
    """A map image, every 4th row and 8th column of it."""
    return None if m is None else {"rpm": plain(m.rpm), "axis": plain(m.axis), "db": plain(m.db[::4, ::8])}


def _diag_panels(m, trial) -> dict:
    """Every panel of the Machinery diagnostics page on the machine as it is now, thinned."""
    from vib_tutorial.view_models import diagnostics as dv

    def body(b) -> dict:
        return {
            "numbers": plain(
                [b.pinion, b.wheel, b.cage, b.flash, b.knock, b.acceleration, *b.whirl, b.crack_open, b.hot]
            ),
            "defect": b.defect,
            "counts": [b.teeth, b.wheel_teeth, b.balls],
        }

    st = dv.strip(m)
    ru = dv.run_up(m)
    sh = dv.shaft(m)
    gears = {}
    for view in range(3):
        g = dv.gear_bearing(m, trial.band(), view)
        gears[str(view)] = {
            "ready": g.ready,
            "freqs": [len(g.freqs), *plain(g.freqs[:1])],
            "amplitude": plain(g.amplitude[::5]),
            "mesh": plain(g.mesh),
            "side": plain([*g.side_f, *g.side_a]),
            "cepstrum": [len(g.quefrency), *plain(g.cepstrum[::5])],
            "rahmonics": plain(g.rahmonics),
            "mesh_period": g.mesh_period,
            "env": plain([*g.env_f[::3], *g.env_a[::3]]),
            "lines": plain([*g.defect_lines, *g.env_side_f, *g.env_side_a]),
            "kurtosis": g.kurtosis,
            "note": g.note,
        }
    return {
        "body": body(dv.body(m)),
        "body then": body(dv.body(m, m.t - 0.1)),
        "strip": [len(st.t), *plain(st.x[::20])],
        "run_up": {
            "frequency": _diag_map(ru.frequency),
            "order": _diag_map(ru.order),
            "tracks": plain([*ru.rpm, *ru.one, *ru.two]),
            "steady": plain([*ru.steady_rpm[::10], *ru.steady_one[::10], *ru.steady_two[::10]]),
            "mode_hz": ru.mode_hz,
            "note": ru.note,
        },
        "gear": gears,
        "shaft": {
            "orbit": plain([*sh.orbit_x[::5], *sh.orbit_y[::5]]),
            "trend": plain([*sh.trend_re, *sh.trend_im]),
            "orders": plain([*sh.rpm, *sh.orders[0], *sh.orders[1], *sh.orders[2]]),
            "note": sh.note,
        },
        "readout": dv.readout(m),
    }


def diagnostics_views() -> dict:
    """`view_models/diagnostics.py`: each trial started as the page starts it (`DIAG_FRAMES` frames, its casing's
    draws replayed), every panel then."""
    from vib_tutorial.course import diagnostics_trials as dt
    from vib_tutorial.view_models.live_machine import LiveMachine

    cases = {}
    for trial in dt.TRIALS:
        m = LiveMachine(trial.shaft, trial.casing())
        m.trip = dt.TRIP
        m.set_ramp(dt.RAMP)
        m.start(rpm=trial.rpm)
        m.stepper.rng = _Replay()  # type: ignore[assignment]
        m.stepper._next = m.stepper.rng.uniform(0.0, 1.0)
        if trial.run:
            m.queue_run_up(trial.run_to, trial.run_s)
        for _ in range(DIAG_FRAMES):
            m.advance(1 / 60)
        cases[trial.name] = {
            "inputs": {"trial": plain(replace(trial, predict=None)), "frames": DIAG_FRAMES},
            "outputs": {"t": m.t, **_diag_panels(m, trial)},
        }
    return {
        "about": "the Machinery diagnostics page's views (view_models/diagnostics.py) on its live machine",
        "cases": cases,
    }


def diagnostics_problems() -> dict:
    """The Machinery diagnostics page's practice problems (`course/diagnostics_trials.PROBLEMS`)."""
    from vib_tutorial.course.diagnostics_trials import PROBLEMS, DiagnosticsTrial

    cases = _problems(PROBLEMS, lambda setup: DiagnosticsTrial(**setup))
    return {
        "about": "the Machinery diagnostics page's practice problems (course/diagnostics_trials.PROBLEMS)",
        "cases": cases,
    }


def _magnets() -> dict:
    """Magnetic bearings: the page's, without its integral or its derivative, too weak for its magnets, and a wider
    gap at a higher bias."""
    from vib_tutorial.core.magnetic_bearing import MagneticBearing

    return {
        "the page's": MagneticBearing(),
        "no integral": MagneticBearing(ki=0.0),
        "no derivative": MagneticBearing(kd=0.0),
        "too weak": MagneticBearing(kp=300.0),
        "a wider gap": MagneticBearing(gap=2e-3, bias=2.0, amplifier_hz=600.0),
    }


MAGNET_S = (0j, 100j, 2000j, -50 + 300j)  # 1/s: G(s) and K_b(s) at these
MAGNET_HZ = (1.0, 50.0, 500.0, 5000.0)  # Hz: the equivalent spring and damper at these
BEARING_SPEEDS = (0.0, 300.0)  # rad/s: the state matrix and the rest state at these


def _bearing_systems() -> dict:
    """The rotors the Bearings page offers, and on magnets: A without its integral, B without its derivative (so
    their controllers differ), and magnets too weak to hold."""
    from dataclasses import replace

    from vib_tutorial.core.magnetic_bearing import MagneticBearing
    from vib_tutorial.course import bearings_trials as bt

    m = bt.MAGNETIC_ROTOR
    return {
        "journal bearings": bt.BearingsTrial(preset=bt.JOURNAL).system(),
        "magnetic bearings": m,
        "magnets: A no integral, B no derivative": m.with_(
            bearing_a=replace(m.bearing_a, magnet=MagneticBearing(ki=0.0)),
            bearing_b=replace(m.bearing_b, magnet=MagneticBearing(kd=0.0)),
        ),
        "magnets too weak": m.with_(
            bearing_a=replace(m.bearing_a, magnet=MagneticBearing(kp=300.0)),
            bearing_b=replace(m.bearing_b, magnet=MagneticBearing(kp=300.0)),
        ),
    }


def _bearing_runs() -> dict:
    """Simulator runs (rad/s, s, N): on magnets the ramp, the hand on journal A held and let go, the shaker, and
    a controller losing its integral as it runs (its states start again where they hold the weight); in journal
    bearings (the films' whole force) the shaker and the hand."""
    from dataclasses import replace

    from vib_tutorial.core.magnetic_bearing import MagneticBearing
    from vib_tutorial.core.rotor import XA

    systems = _bearing_systems()
    m = systems["magnetic bearings"]
    plain_a = m.with_(bearing_a=replace(m.bearing_a, magnet=MagneticBearing(ki=0.0)))
    return {
        "magnets: ramp, hand, shaker, a controller changed": (
            m,
            [
                ["accel", 3000.0 / 60 * 2 * math.pi],
                ["target", 300.0],
                ["advance", 0.15],
                ["hand", 3.0, -2.0, XA],
                ["advance", 0.1],
                ["hand", 0.0, 0.0, XA],
                ["shake", 2.0, 0.0, 120.0],
                ["advance", 0.15],
                ["system", plain_a],
                ["advance", 0.1],
            ],
        ),
        "journal bearings: shaker and hand": (
            systems["journal bearings"],
            [
                ["accel", 2000.0 / 60 * 2 * math.pi],
                ["target", 150.0],
                ["advance", 0.1],
                ["shake", 1.5, 0.5, 60.0],
                ["advance", 0.1],
                ["hand", 0.0, 4.0, XA],
                ["advance", 0.05],
            ],
        ),
    }


def bearings_model() -> dict:
    from vib_tutorial.core.rotor_modes import synchronous_response, whirl_modes
    from vib_tutorial.core.rotor_simulator import RotorSimulator
    from vib_tutorial.course import bearings_trials as bt
    from vib_tutorial.view_models.jeffcott import RPM

    cases: dict[str, Any] = {}
    for name, b in _magnets().items():
        a, bb, c = b.state_space()
        k, cb = b.equivalent(np.array(MAGNET_HZ))
        cases[f"magnet: {name}"] = {
            "inputs": {"magnet": plain(b), "s": plain(list(MAGNET_S)), "hz": list(MAGNET_HZ)},
            "outputs": {
                "force_constant": b.force_constant,
                "current_gain": b.current_gain,
                "negative_stiffness": b.negative_stiffness,
                "capacity": b.capacity,
                "touchdown": b.touchdown,
                "n_states": b.n_states,
                "a": plain(a),
                "b": plain(bb),
                "c": plain(c),
                "gain": plain([complex(b.gain(s)) for s in MAGNET_S]),
                "dynamic_stiffness": plain([complex(b.dynamic_stiffness(s)) for s in MAGNET_S]),
                "k_b": plain(k),
                "c_b": plain(cb),
                "damped_band": plain(list(b.damped_band())),
            },
        }
    for name, s in _bearing_systems().items():
        D0, pinned0 = s.support_stiffness(0j)
        D1, pinned1 = s.support_stiffness(300j)
        out: dict[str, Any] = {
            "n_control": s.n_control,
            "n_states": s.n_states,
            "state_matrix": plain([s.state_matrix(w) for w in BEARING_SPEEDS]),
            "input_matrix": plain(s.input_matrix()),
            "static_state": plain([s.static_state(w) for w in BEARING_SPEEDS]),
            "static_deflection": plain([s.static_deflection(w) for w in BEARING_SPEEDS]),
            "rest_deflection": plain(s.rest_deflection(0.3)),
            "support_stiffness": [
                {"D": plain(np.diag(D0)), "pinned": list(pinned0)},
                {"D": plain(np.diag(D1)), "pinned": list(pinned1)},
            ],
            "synchronous_response": plain(synchronous_response(s, np.array([100.0, 300.0, 600.0]))),
            "whirl_modes": [_whirl_kept(plain(whirl_modes(s, rpm / RPM))) for rpm in ROTOR_RPM],
        }
        cases[name] = {"inputs": {"system": plain(s), "speeds": list(BEARING_SPEEDS)}, "outputs": out}
    for name, (system, script) in _bearing_runs().items():
        sim = RotorSimulator(system)
        rows: dict[str, list] = {"t": [], "q": [], "omega": [], "control": []}
        for step in script:
            if step[0] == "accel":
                sim.accel = step[1]
            elif step[0] == "target":
                sim.target = step[1]
            elif step[0] == "hand":
                sim.hand, sim.hand_at = complex(step[1], step[2]), step[3]
            elif step[0] == "shake":
                sim.shake, sim.shake_hz = complex(step[1], step[2]), step[3]
            elif step[0] == "system":
                sim.set_system(step[1])
            else:
                r = sim.advance(step[1])
                rows["t"] += list(r.t[::EVERY])
                rows["q"] += list(r.q[::EVERY])
                rows["omega"] += list(r.omega[::EVERY])
                rows["control"] += list(r.control[::EVERY]) if r.control is not None else []
        steps = [[x if not hasattr(x, "matrices") else plain(x) for x in step] for step in script]
        cases[f"run: {name}"] = {
            "inputs": {"system": plain(system), "script": steps, "every": EVERY},
            "outputs": {
                **{k: plain(v) for k, v in rows.items()},
                "state": plain(sim.state),
                "step_size": sim.step_size(),
            },
        }
    presets = [bt.BearingsTrial(preset=p).base for p in bt.PRESETS]
    cases["presets"] = {
        "inputs": {},
        "outputs": [
            {"name": p.name, "system": plain(p.system), "top_rpm": p.top_rpm, "target_rpm": p.target_rpm}
            for p in presets
        ],
    }
    return {
        "about": "The Bearings page's model (core/magnetic_bearing.py, the magnets in core/rotor.py and "
        "rotor_simulator.py, the shaker)",
        "cases": cases,
    }


def _bearing_live_scripts() -> dict:
    """The Bearings page's live runs (frames of 1/60 s, or ("speed", rpm), ("hand", f), ("shake", f, hz),
    ("system", s)): journal bearings holding two speeds (the locus) and pushed by hand, linearized films, magnets
    shaken at two frequencies with a box changed between (the stiffness points go stale), magnets too weak
    landing on their backup bearings, and plain springs pushed by hand."""
    from dataclasses import replace

    from vib_tutorial.core.magnetic_bearing import MagneticBearing
    from vib_tutorial.core.rotor import RotorSystem
    from vib_tutorial.course import bearings_trials as bt

    journal = bt.BearingsTrial(preset=bt.JOURNAL).system()
    m = bt.MAGNETIC_ROTOR
    stiffer = m.with_(
        bearing_a=replace(m.bearing_a, magnet=MagneticBearing(kp=5000.0)),
        bearing_b=replace(m.bearing_b, magnet=MagneticBearing(kp=5000.0)),
    )
    weak = m.with_(
        bearing_a=replace(m.bearing_a, magnet=MagneticBearing(kp=300.0)),
        bearing_b=replace(m.bearing_b, magnet=MagneticBearing(kp=300.0)),
    )
    return {
        "journal bearings: two held speeds, then the hand": (
            journal,
            500.0,
            [170, ("speed", 1000.0), 160, ("hand", 3j), 15, ("hand", 0j), 30],
        ),
        "linearized films: a held speed": (journal.with_(nonlinear_films=False), 800.0, [200]),
        "magnets: shaken at two frequencies, a box changed": (
            m,
            0.0,
            [("shake", 2.0, 100.0), 60, ("shake", 2.0 + 1.0j, 300.0), 60, ("system", stiffer), 50],
        ),
        "magnets too weak: landed": (weak, 0.0, [5, ("hand", 2.0), 5, ("hand", 0j), 60]),
        "plain springs: the hand": (RotorSystem(gravity=9.81), 600.0, [80, ("hand", 4.0 - 2.0j), 20, ("hand", 0j), 20]),
    }


def bearings_live() -> dict:
    from vib_tutorial.view_models.live_bearing import LiveBearing

    cases = {}
    for name, (system, rpm, script) in _bearing_live_scripts().items():
        live = LiveBearing(system, rpm)
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
            elif step[0] == "speed":
                live.set_speed(step[1])
            elif step[0] == "hand":
                live.hand(step[1])
            elif step[0] == "shake":
                live.shake(step[1], step[2])
            elif step[0] == "system":
                live.set_system(step[1])
        n = live.journal.size
        steps = [s if isinstance(s, int) else [s[0], *(plain(x) for x in s[1:])] for s in script]
        cases[name] = {
            "inputs": {"system": plain(system), "rpm": rpm, "script": steps},
            "outputs": {
                "every": EVERY,
                "t": plain(live.journal.t[:n:EVERY]),
                "journal": plain(live.journal.y[:n:EVERY]),
                "last": plain(live.journal.y[n - 1]),
                "loci": plain(live.loci),
                "stiffness": plain(live.stiffness),
                "landed": live.landed,
                "tripped": live.tripped,
                "time": live.t,
            },
        }
    return {"about": "The Bearings page's live rotor (view_models/live_bearing.py)", "cases": cases}


BEARINGS_FRAMES = 270  # frames of 1/60 s each trial is run as the page starts it


def _bearings_panels(live, theory: bool) -> dict:
    """The Bearings page's panels on a live rotor: the journal now and half a second back, cut free, the two tabs,
    the readout, the strip (thinned), the shaft's angle and the picked parts' boxes."""
    from vib_tutorial.view_models import bearings as view

    back = live.t - 0.5
    film = view.fluid_film(live, theory)
    strip = view.strip(live, 2.0)

    def body(b) -> dict:
        # places to 1e-9 of the clearance: a y the shaker along x leaves at round-off (1e-14) reads 0
        out = plain(b)
        for k in ("x", "y", "trail_x", "trail_y"):
            out[k] = plain(np.round(np.asarray(getattr(b, k), dtype=float), 9) + 0.0)
        return out

    boxes = {}
    for element in (0, 1):
        specs = view.element_boxes(live.system, element)
        boxes[str(element)] = {
            "boxes": [[b.label, b.unit, b.value, b.scale, b.low, b.high, b.decimals] for b in specs],
            "edited": [plain(view.edited(live.system, element, k, 1.1 * b.value)) for k, b in enumerate(specs)],
        }
    return {
        "body": body(view.body(live)),
        "body_at": body(view.body(live, back)),
        "free_body": plain(view.free_body(live, None, None)),
        "free_body_at": plain(view.free_body(live, None, back)),
        "film": plain(film),
        "coefficients": view.coefficients(film),
        "magnetic": plain(view.magnetic(live, theory)),
        "readout": view.readout(live),
        "strip": {
            "t": plain(strip.t[::EVERY]),
            "x": plain(np.round(strip.x[::EVERY], 6) + 0.0),
            "y": plain(np.round(strip.y[::EVERY], 6) + 0.0),
        },
        "phase": view.phase(live),
        "phase_at": view.phase(live, back),
        "hand_force": plain(view.hand_force(live.system, 0.3 - 0.2j)),
        "boxes": boxes,
    }


def _bearings_run(trial, frames: int, script=()) -> tuple:
    """A trial started as the page starts it (its rotor, the trip, the ramp, the speed, the shaker), run `frames`
    frames, then `script`'s steps (frames, or ("hand", drag), ("box", element, which, shown))."""
    from vib_tutorial.course.bearings_trials import SHAKE, TRIP
    from vib_tutorial.view_models import bearings as view
    from vib_tutorial.view_models.live_bearing import LiveBearing

    system = trial.system()
    live = LiveBearing(system, 0.0)
    live.trip = TRIP
    live.set_ramp(trial.ramp)
    live.start(system, 0.0)
    live.set_speed(trial.running_rpm())
    live.shake(SHAKE if trial.shaking else 0.0, trial.shake_hz)
    for _ in range(frames):
        live.advance(1 / 60)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "hand":
            live.hand(view.hand_force(live.system, step[1]))
        elif step[0] == "box":
            live.set_system(view.edited(live.system, step[1], step[2], step[3]))
    return live


def bearings_views() -> dict:
    """`view_models/bearings.py`: each trial's rotor run live as the page starts it (`BEARINGS_FRAMES` frames), its
    panels then (Too little gain pushed first, as round-off would); and the journal bearings pushed by hand, then a box
    changed (the locus going stale)."""
    from vib_tutorial.course import bearings_trials as bt

    cases = {}
    # Too little gain falls from wherever round-off starts it, machine to machine: pushed first, it falls from there
    kick = (("hand", 0.05), 5, ("hand", 0j), 120)
    runs = [
        (t.name, t, 5, kick) if t.name == "Too little gain" else (t.name, t, BEARINGS_FRAMES, ()) for t in bt.TRIALS
    ]
    runs.append(
        (
            "pushed by hand, a box changed",
            bt.TRIALS[0],
            BEARINGS_FRAMES,
            (("hand", 0.4 + 0.3j), 10, ("hand", 0j), 20, ("box", 1, 3, 20.0), 20),
        )
    )
    for name, trial, frames, script in runs:
        live = _bearings_run(trial, frames, script)
        steps = [s if isinstance(s, int) else [s[0], *(plain(x) for x in s[1:])] for s in script]
        cases[name] = {
            "inputs": {"trial": plain(trial), "frames": frames, "script": steps},
            "outputs": {
                "t": live.t,
                "loci": len(live.loci),
                "stiffness": len(live.stiffness),
                **_bearings_panels(live, trial.theory),
                "theory": _bearings_panels(live, True)["film"] if not trial.theory else None,
            },
        }
    return {"about": "the Bearings page's views (view_models/bearings.py) on its live rotor", "cases": cases}


def bearings_problems() -> dict:
    """The Bearings page's practice problems (`course/bearings_trials.PROBLEMS`)."""
    from vib_tutorial.course.bearings_trials import PROBLEMS, BearingsTrial

    cases = _problems(PROBLEMS, lambda setup: BearingsTrial(**setup))
    return {"about": "the Bearings page's practice problems (course/bearings_trials.PROBLEMS)", "cases": cases}


def _builder_rotors() -> dict:
    """Every rotor the Rotor builder's trials start from, with the top speed its sweep runs to."""
    from vib_tutorial.course import rotor_builder_trials as rt

    return {
        "uniform": (rt.UNIFORM, 30000.0),
        "stubby": (rt.STUBBY, 30000.0),
        "quarter disc": (rt.QUARTER_DISC, 15000.0),
        "free": (rt.FREE, 10000.0),
        "overhung": (rt.OVERHUNG, 10000.0),
        "compressor": (rt.COMPRESSOR, 20000.0),
        "films": (rt.FILMS, 10000.0),
        "magnets": (rt.MAGNETS, 10000.0),
        "sealed": (rt.SEALED, 10000.0),
        "on pedestals": (rt.ON_PEDESTALS, 8000.0),
        "internal": (rt.INTERNAL, 8000.0),
        "opening": (rt.OPENING_ROTOR, 8000.0),
    }


def _sixth(x) -> Any:
    """To 1e-6: a damping or whirl ratio at round-off (a free rotor's, a line's) reads 0."""
    return plain(np.round(np.asarray(x, dtype=float), 6) + 0.0)


def _builder_modes(m, branches: int = 8) -> dict:
    k = min(branches, m.hz.size)
    return {
        "hz": plain(m.hz[:k]),
        "zeta": _sixth(m.zeta[:k]),
        "whirl": _sixth(m.whirl[:k]),
        "rigid": m.rigid,
        "roots": plain(m.roots),
        "count": int(m.hz.size),
    }


def rotor_builder_model() -> dict:
    """`core/rotor_builder.py` and `rotor_builder_sweep.py` on every trial's rotor: the mesh, the matrices, the loads, the parts, the modes at three speeds
    in full and in the Ritz basis, the slowest mode, a sweep (31 speeds), the unbalance response and a mode's
    deflection; then the edits and the check's complaints. The matrices are whole for the oil films' rotor and the
    opening one (on pedestals), their diagonals and row sums for the rest."""
    import dataclasses

    from vib_tutorial.core import rotor_builder as rb
    from vib_tutorial.core import rotor_builder_sweep as rs

    cases = {}
    for name, (rotor, top) in _builder_rotors().items():
        a = rb.assemble(rotor)
        speeds = [0.0, 0.5 * top * rb.RPM, top * rb.RPM]
        basis = a.basis(0.5 * top * rb.RPM)
        small = name in ("films", "opening")  # whole matrices: an oil film at speed, pedestals and dampers
        matrices = {"K": a.stiffness(speeds[1]), "C": a.damping(speeds[1]), "M": a.M, "G": a.G, "H": a.H}

        sw = rs.sweep(a, top, n_speeds=31)
        rpm = np.linspace(0.0, top, 9)
        Q = rs.unbalance_response(a, rpm)
        node = rotor.node_at(rotor.discs[0].z) if rotor.discs else rotor.nodes.size // 2
        z, x, y = rb.deflection(rotor, 1e-3 * np.sin(0.7 * np.arange(rotor.n_dof)), 4)
        cases[name] = {
            "inputs": {"rotor": plain(rotor), "top_rpm": top},
            "outputs": {
                "nodes": plain(rotor.nodes),
                "element_sections": plain(rotor.element_sections),
                "n_dof": rotor.n_dof,
                "translations": plain(rotor.translations()),
                "planes": plain(rotor.planes()),
                "mass": rotor.mass,
                "loads": plain(a.loads),
                "labels": [rb.dof_label(rotor, d) for d in range(rotor.n_dof)],
                "parts": [[p.owner[0], p.owner[1], p.label, list(p.dofs), p.phi, p.length] for p in a.parts],
                "matrices": {
                    k: plain(v) if small else {"diag": plain(np.diag(v)), "rows": plain(v.sum(axis=1))}
                    for k, v in matrices.items()
                },
                "n_states": a.n_states,
                "modes": [_builder_modes(rb.modes(a, w)) for w in speeds],
                "basis_size": None if basis is None else int(basis.T.shape[1]),
                "basis_modes": [_builder_modes(rb.modes(a, w, basis)) for w in speeds],
                "lowest": a.lowest_frequency(speeds[1]),
                "lowest_basis": a.lowest_frequency(speeds[1], basis),
                # (none for the free rotor: its rigid-body roots' round-off sets its criticals and onset)
                "sweep": None
                if name == "free"
                else {
                    "rpm": plain(sw.rpm),
                    "hz": plain(sw.hz),
                    "zeta": _sixth(sw.zeta),
                    "whirl": _sixth(sw.whirl),
                    "least": _sixth(sw.least),
                    "criticals": [[c.rpm, c.whirl, c.zeta, c.branch] for c in sw.criticals],
                    "onset": sw.onset,
                },
                "response_rpm": plain(rpm),
                "orbit": plain(rs.orbit(Q, node)),
                "lag": plain(rs.lag(Q, node, rotor)),
                "node": node,
                "deflection": {"z": plain(z), "x": plain(x), "y": plain(y)},
            },
        }
    from vib_tutorial.course import rotor_builder_trials as rt

    r = rt.COMPRESSOR
    edits = {
        "split": r.split(2, 0.45),
        "split at an end": r.split(2, 0.25),
        "longer": r.replace_section(1, dataclasses.replace(r.sections[1], length=0.2)),
        "without the first": r.without_section(0),
        "without the middle": r.without_section(2),
        "without the last": r.without_section(4),
        "with a section": r.with_section(),
        "without a disk": r.without_part("disc", 1),
        "with a seal": r.with_part("seal", rb.Seal(0.6)),
    }
    broken = {
        "no shaft": dataclasses.replace(r, sections=()),
        "a bore too big": dataclasses.replace(r, sections=(rb.Section(0.5, 0.05, 0.06),)),
        "off the shaft": dataclasses.replace(r, discs=(rb.DISC_LIBRARY[0].at(1.5),)),
        "two bearings together": dataclasses.replace(r, bearings=(rb.Bearing(0.2), rb.Bearing(0.2))),
        "a pedestal with no mass": dataclasses.replace(
            r, bearings=(rb.Bearing(0.2, pedestal=rb.Pedestal(mx=0.0)), rb.Bearing(0.7))
        ),
        "too many nodes": dataclasses.replace(
            r, sections=tuple(rb.Section(0.1, 0.05, 0.0, rb.STEEL, 12) for _ in range(6))
        ),
        "a film on one bearing": dataclasses.replace(r, bearings=(rb.Bearing(0.2, rb.BearingKind.FILM),)),
    }

    def complaint(rotor):
        try:
            rb.assemble(rotor)
        except rb.RotorError as e:
            return str(e)
        return None

    return {
        "about": "the Rotor builder's model (core/rotor_builder.py, rotor_builder_sweep.py) on its trials' rotors",
        "cases": cases,
        "edits": {
            "rotor": plain(r),
            "out": {k: plain(v) for k, v in edits.items()},
            "part_at": [r.part_at("disc", 0.36, 0.02), r.part_at("disc", 0.45, 0.02), r.part_at("bearing", 0.7)],
            "section_at": [r.section_at(z) for z in (-0.1, 0.0, 0.15, 0.2, 0.62, 1.0, 1.1)],
            "outer_at": [r.outer_at(z) for z in (0.0, 0.15, 0.2, 0.62, 1.0, 1.1)],
        },
        "broken": {k: {"rotor": plain(v), "error": complaint(v)} for k, v in broken.items()},
        "library": [plain(t.at(0.5)) for t in rb.DISC_LIBRARY],
    }


def _builder_scripts() -> dict:
    """The Rotor builder's live run, scripted: what the reader does, a `look` taking a snapshot."""
    import dataclasses

    from vib_tutorial.course import rotor_builder_trials as rt

    c = rt.COMPRESSOR
    stiffer = dataclasses.replace(c, bearings=tuple(dataclasses.replace(b, kxx=8e7, kyy=8e7) for b in c.bearings))
    heavier = dataclasses.replace(c, discs=(dataclasses.replace(c.discs[0], mass=2 * c.discs[0].mass), *c.discs[1:]))
    o = rt.OVERHUNG
    huge = dataclasses.replace(o, discs=(dataclasses.replace(o.discs[0], unbalance=0.5),))  # kg·m: it trips
    look = ["look"]
    return {
        "run-up": (
            rt.OPENING_ROTOR,
            [["ramp", 2000.0], ["start", 4000.0, False], ["advance", 0.5, 30], look, ["advance", 1.7, 4], look],
        ),
        "films": (
            rt.FILMS,
            [
                ["start", 4000.0, True],
                ["advance", 0.2, 12],
                ["tap", 3, 0.0, -2e-3],
                ["advance", 0.1, 6],
                look,
                ["ramp", 3000.0],
                ["speed", 6000.0],
                ["advance", 0.8, 8],
                look,
            ],
        ),
        "magnets": (
            rt.MAGNETS,
            [
                ["start", 2000.0, True],
                ["push", 3, 50.0, 20.0],
                ["advance", 0.2, 12],
                look,
                ["push", 3, 0.0, 0.0],
                ["advance", 0.15, 9],
                look,
            ],
        ),
        "edits": (
            c,
            [
                ["start", 3000.0, True],
                ["advance", 0.3, 18],
                ["rotor", stiffer],
                ["advance", 0.1, 6],
                look,
                ["rotor", heavier],
                look,
                ["advance", 0.1, 6],
                ["rotor", c.split(2, 0.45)],
                look,
                ["advance", 0.1, 6],
                ["rotor", c.without_part("disc", 2)],
                look,
                ["advance", 0.1, 6],
                look,
            ],
        ),
        # on anisotropic supports: a round rotor's pairs (and a circular whirl's largest translation) are ties
        "swing": (
            rt.ON_PEDESTALS,
            [["start", 0.0, False], ["swing", 0, 1e-4], ["advance", 0.1, 6], look, ["swing", 999, 1e-4], look],
        ),
        "spinning swing": (
            rt.ON_PEDESTALS,
            [["start", 3000.0, True], ["swing", 1, 1e-4], ["advance", 0.2, 4], look],
        ),
        "pedestals": (rt.ON_PEDESTALS, [["start", 2500.0, True], ["push", 2, 0.0, -40.0], ["advance", 0.3, 18], look]),
        "seals": (rt.SEALED, [["start", 3000.0, True], ["tap", 4, 1e-3, 0.0], ["advance", 0.2, 12], look]),
        "trip": (huge, [["start", 3000.0, True], ["advance", 0.5, 5], look, ["advance", 0.1, 1], look]),
    }


def _builder_look(live) -> dict:
    rotor = live.rotor
    picks = (
        [("disc", i) for i in range(len(rotor.discs))]
        + [("bearing", i) for i in range(len(rotor.bearings))]
        + [("seal", i) for i in range(len(rotor.seals))]
        + [("pedestal", i) for i, b in enumerate(rotor.bearings) if b.pedestal is not None]
    )
    n = live.record.size
    last = live.sweeps[-1].tracked
    speed, vectors, _ = last.arrays() if len(last.speed) else (np.zeros(0), np.zeros((0, 0, 2), complex), None)
    return {
        "t": live.t,
        "rpm": live.rpm,
        "target": live.target,
        "phase": live.phase,
        "owed": live.owed,
        "tripped": live.tripped,
        "held": live.held,
        "q": plain(live.q),
        "qdot": plain(live.qdot),
        "energy": live.energy(),
        "acceleration": plain(live.acceleration()),
        "moments": plain(live.moments()),
        "bearing_forces": plain(np.round(live.bearing_forces(), 9)),
        # to 1e-9 N (N·m): a disk at a node that hardly tilts has a gyroscopic moment of round-off, a mode swung
        # in x a bearing's y force
        "parts": [
            [
                k,
                i,
                {
                    name: plain(complex(round(v.real, 9), round(v.imag, 9)))
                    for name, v in live.part_forces((k, i)).items()
                },
            ]
            for k, i in picks
        ],
        "swing": live.largest_swing(0.5),
        "record": {
            "size": n,
            "rows": plain(live.record.y[[0, n // 2, n - 1]]) if n else [],
            "t": plain(live.record.t[[0, n // 2, n - 1]]) if n else [],
        },
        "sweeps": [s.stale for s in live.sweeps],
        "sweep": {"count": int(speed.size), "speed": plain(speed[-3:]), "vectors": plain(vectors[-3:])},
        "edits": plain(live.edits),
        "jumps": [[j.t, j.energy] for j in live.jumps],
        "changed_at": live.changed_at,
    }


def builder_live() -> dict:
    """`view_models/live_builder.py`'s run, scripted (`_builder_scripts`): started, ramped, pushed, tapped, swung,
    edited and tripped, a snapshot at each `look`: the motion (q, q', q''), the energy, the moments and forces, the
    record's first, middle and last rows, the Bode points' last three, the marks and the jumps. Never z: the Ritz
    basis' vectors' signs are the solver's."""
    from vib_tutorial.view_models.live_builder import LiveBuilder

    scripts = _builder_scripts()
    cases = {}
    for name, (rotor, steps) in scripts.items():
        live = LiveBuilder(rotor)
        out = []
        for step in steps:
            kind = step[0]
            if kind == "start":
                live.start(rotor, step[1], step[2])
            elif kind == "ramp":
                live.set_ramp(step[1])
            elif kind == "speed":
                live.set_speed(step[1])
            elif kind == "advance":
                out.append({"steps": [live.advance(step[1] / step[2]) for _ in range(step[2])]})
            elif kind == "push":
                live.push(step[1], complex(step[2], step[3]))
            elif kind == "tap":
                live.tap(step[1], complex(step[2], step[3]))
            elif kind == "swing":
                out.append({"swung": live.swing(step[1], step[2])})
            elif kind == "rotor":
                out.append({"carried": live.set_rotor(step[1])})
            else:
                out.append(_builder_look(live))
        plain_steps = [[step[0], plain(step[1]), *step[2:]] if step[0] == "rotor" else step for step in steps]
        cases[name] = {"inputs": {"rotor": plain(rotor), "steps": plain_steps}, "outputs": out}
    return {"about": "the Rotor builder's live run (view_models/live_builder.py), scripted", "cases": cases}


BUILDER_FRAMES = 30  # the frames each Rotor builder trial runs before its panels are read


BUILDER_WHOLE = ("A stepped compressor rotor", "A seal's swirl")  # their Campbell and response curves kept whole


def _five(x: Any) -> Any:
    """To 5 significant figures."""
    return plain(np.array([float(f"{v:.5g}") for v in np.atleast_1d(x)]))


def _digest(view: Any) -> Any:
    """A view's long arrays as their size, finite count, the sum of log₁₀|x| over the finite nonzero values (a plain
    sum is the near-singular peak's alone on an undamped rotor, which moves with the machine's BLAS) and every
    tenth value, to 5 figures: the sweep's own numbers are `rotor_builder_model`'s."""
    if isinstance(view, dict):
        return {k: _digest(v) for k, v in view.items()}
    if isinstance(view, list) and len(view) > 20 and all(isinstance(x, (int, float, str)) for x in view):
        a = np.array([np.nan if isinstance(x, str) else x for x in view], dtype=float)
        return {
            "size": a.size,
            "finite": int(np.isfinite(a).sum()),
            "logs": _five(np.log10(np.abs(a[np.isfinite(a) & (a != 0)])).sum()),
            "every": _five(a[::10]),
        }
    if isinstance(view, list):
        return [_digest(v) for v in view]
    return view


def _builder_panels(state, run, display, whole: bool = False) -> dict:
    """What every Rotor builder panel shows of the state and its run now (the long curves `_digest`ed unless
    `whole`)."""
    from vib_tutorial.view_models import rotor_builder as vb

    rotor = state.rotor
    rpm = run.rpm if run is not None else state.rpm
    s = vb.swept(rotor, state.top_rpm)
    curve = vb.steady(rotor, state.top_rpm)
    probe = vb.probe_at(state)
    body, what = vb.free_body(state, run, display)
    whirl = vb.whirl_view(run)
    out = {
        "side": plain(vb.side_view(state, run, display, 1.0)),
        "whirl": None
        if whirl is None
        else {
            "q": plain(whirl.q),
            "orbits": len(whirl.orbits),
            "lengths": [len(o) for o in whirl.orbits],
            "ends": plain([o[[0, -1]] if len(o) else [] for o in whirl.orbits]),
        },
        "body": plain(body),
        "what": what,
        "rows": vb.mode_rows(rotor, rpm),
        "summary": vb.summary(rotor, rpm),
        "campbell": (plain if whole else lambda v: _digest(plain(v)))(vb.campbell_view(state, s, rpm))
        if not isinstance(s, str)
        else s,
        "response": (plain if whole else lambda v: _digest(plain(v)))(
            vb.response_view(state, run, None if isinstance(curve, str) else curve, None if isinstance(s, str) else s)
        ),
        "assembly": vb.assembly_view(state, rpm).note,
        "probe": probe,
        "body_part": vb.body_part(state),
    }
    if run is not None:
        out["flexibility"] = vb.flexibility(run, probe)
        out["hand"] = plain(vb.hand_force(run, probe, 1e-3))
        out["tap"] = plain(vb.tap_impulse(run, probe))
        out["reach"] = vb.recent_reach(run)
    return out


def builder_views() -> dict:
    """`view_models/rotor_builder.py`: each trial's (and the opening's) rotor run live as the page starts it
    (`live`), its side view and free body drawn every frame for `BUILDER_FRAMES` frames, every panel then; the
    compressor pushed and tapped by hand (`hand_force`, `tap_impulse`), and edited as it runs (its points going
    stale); the Assembly tab on every kind of part and matrix; and the readout of a rotor that can't be worked out."""
    import dataclasses

    from vib_tutorial.course import rotor_builder_trials as rt
    from vib_tutorial.view_models import rotor_builder as vb

    def run_frames(state, run, display, frames, between=None):
        for f in range(frames):
            if between is not None:
                between(f, run)
            run.advance(1 / 60)
            vb.side_view(state, run, display, 1.0)
            vb.free_body(state, run, display)

    cases = {}
    states = {"opening": rt.OPENING, **{t.name: t for t in rt.TRIALS}}
    for name, state in states.items():
        run, display = vb.live(state), vb.Display()
        run_frames(state, run, display, BUILDER_FRAMES)
        cases[name] = {
            "inputs": {"state": plain(state)},
            "outputs": _builder_panels(state, run, display, name in BUILDER_WHOLE),
        }

    compressor = rt.TRIALS[5]

    def hands(f, run):
        if f == 10:
            run.push(3, vb.hand_force(run, 3, 2e-3))
        elif f == 20:
            run.push(3, 0j)
            run.tap(5, vb.tap_impulse(run, 5))

    run, display = vb.live(compressor), vb.Display()
    run_frames(compressor, run, display, BUILDER_FRAMES, hands)
    cases["pushed, let go, tapped"] = {
        "inputs": {"state": plain(compressor), "script": [[10, "push", 3, 2e-3], [20, "let go", 3], [20, "tap", 5]]},
        "outputs": _builder_panels(compressor, run, display),
    }
    stiffer = dataclasses.replace(
        compressor.rotor,
        bearings=tuple(dataclasses.replace(b, kxx=8e7, kyy=8e7) for b in compressor.rotor.bearings),
    )
    edited = compressor.with_(rotor=stiffer)
    run, display = vb.live(compressor), vb.Display()
    run_frames(compressor, run, display, BUILDER_FRAMES, lambda f, r: f == 15 and r.set_rotor(stiffer))
    cases["edited as it runs"] = {
        "inputs": {"state": plain(compressor), "edited": plain(edited), "at": 15},
        "outputs": _builder_panels(edited, run, display),
    }
    broken = compressor.with_(rotor=dataclasses.replace(compressor.rotor, bearings=()))
    cases["can't be worked out"] = {
        "inputs": {"state": plain(broken)},
        "outputs": {
            "side": plain(vb.side_view(broken, None, vb.Display(), 1.0)),
            "summary": vb.summary(broken.rotor, broken.rpm),
            "assembly": plain(vb.assembly_view(broken, broken.rpm)),
            "body": vb.free_body(broken, None, vb.Display())[1],
        },
    }
    assembly = {}
    picks = [
        (compressor, ("section", 2)),
        (compressor, ("disc", 2)),
        (compressor, ("bearing", 1)),
        (compressor, None),
        (rt.TRIALS[0], ("section", 0)),
        (states["opening"], ("pedestal", 1)),
        (states["opening"], ("bearing", 0)),
        (rt.TRIALS[6], ("seal", 0)),
    ]
    films = vb.BuilderState("", "", rt.FILMS, rpm=3000.0, picked=("bearing", 0))
    magnets = vb.BuilderState("", "", rt.MAGNETS, rpm=3000.0, picked=("bearing", 1))
    rayleigh = rt.TRIALS[0].with_(rotor=dataclasses.replace(rt.UNIFORM, theory=vb.Theory.RAYLEIGH))
    every = {("section", 2), ("disc", 2)}  # every matrix for these; K alone (and C on a film) for the rest
    for state, picked in [*picks, (films, ("bearing", 0)), (magnets, ("bearing", 1)), (rayleigh, ("section", 1))]:
        kinds = vb.MATRICES if picked in every and state is compressor else (vb.Matrix.K, vb.Matrix.C)
        for matrix in kinds:
            st = state.with_(picked=picked, matrix=matrix)
            key = f"{state.name or state.rotor.discs[0].name if state.rotor.discs else state.name}, {picked}, {matrix.name}"
            assembly[key] = {"state": plain(st), "rpm": st.rpm, "view": plain(vb.assembly_view(st, st.rpm))}
    return {
        "about": "the Rotor builder's views (view_models/rotor_builder.py) on its live rotor",
        "cases": cases,
        "assembly": assembly,
    }


def builder_problems() -> dict:
    """The Rotor builder page's practice problems (`course/rotor_builder_trials.PROBLEMS`)."""
    from vib_tutorial.course.rotor_builder_trials import PROBLEMS
    from vib_tutorial.view_models.rotor_builder import BuilderState

    cases = _problems(PROBLEMS, lambda setup: BuilderState("", "", **setup), digits=4)  # a free shaft: near-rigid
    return {
        "about": "the Rotor builder page's practice problems (course/rotor_builder_trials.PROBLEMS)",
        "cases": cases,
    }


def _jeffcott_live_scripts() -> dict:
    """The Jeffcott rotor page's runs: through the critical (the tracker's revolutions), the off-center disk tapped
    at speed and the overhung one at rest (the rings' peaks, the tilt's too), the long shaft with its mass (its
    modal coordinates, a full M⁻¹) and made massless as it runs, weights, plane weights and the skew put on live,
    and a push let go."""
    from vib_tutorial.core.rotor import PlaneWeight
    from vib_tutorial.course import jeffcott_trials as jt

    presets = {name: jt._preset(name).system for name in jt.PRESETS}
    classic = presets[jt.CLASSIC]
    weighted = classic.with_(
        weights=(1e-5 * cmath.exp(1j),),
        plane_weights=(PlaneWeight(0.1, 6e-6 * cmath.exp(-0.5j)),),
        skew=math.radians(0.1),
    )
    return {
        "through the critical": (classic, 2500.0, [180], 1000.0),
        "off-center, tapped at speed": (presets[jt.OFF_CENTER], 3000.0, [70, ("tap",), 70], 3000.0),
        "overhung, tapped at rest": (presets[jt.OVERHUNG], 0.0, [5, ("tap",), 65], 500.0),
        "long shaft with its mass, tapped, made massless": (
            presets[jt.LONG],
            2000.0,
            [40, ("tap",), 65, ("system", presets[jt.LONG].with_(density=0.0)), 30],
            4000.0,
        ),
        "weights and skew put on live, a push let go": (
            classic,
            1200.0,
            [60, ("system", weighted), 40, ("hand", 1.0 - 2.0j), 15, ("hand", 0j), 65],
            2000.0,
        ),
    }


def jeffcott_live() -> dict:
    from vib_tutorial.view_models.live_rotor import LiveRotor

    cases = {}
    for name, (system, rpm, script, ramp) in _jeffcott_live_scripts().items():
        live = LiveRotor(system, 0.0)
        live.set_ramp(ramp)
        live.set_speed(rpm)
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
            elif step[0] == "tap":
                live.tap()
            elif step[0] == "hand":
                live.hand(step[1])
            elif step[0] == "system":
                live.set_system(step[1])
        n = live.record.size
        every = 4 * EVERY
        sweeps = []
        for sw in live.sweeps:
            w, v, peaks = sw.sweep.arrays()
            sweeps.append(
                {
                    "stale": sw.stale,
                    "rate": sw.sweep.rate,
                    "speed": plain(w),
                    "vectors": plain(v),
                    "peaks": plain(peaks),
                    "vectors2": plain(np.array(sw.sweep.vectors2).reshape(v.shape)),
                }
            )
        steps = [s if isinstance(s, int) else [s[0], *(plain(x) for x in s[1:])] for s in script]
        cases[name] = {
            "inputs": {"system": plain(system), "rpm": rpm, "script": steps, "ramp": ramp},
            "outputs": {
                "every": every,
                "t": plain(live.record.t[:n:every]),
                "columns": plain(live.record.y[:n:every]),
                "sweeps": sweeps,
                "rings": plain(live.rings),
                # at rest a ring's forward and backward whirl are one mode: which the decay measures is a tie
                "decays": [plain(replace(d, hz=abs(d.hz)) if d.rpm == 0 else d) for d in live.decays],
                "edits": plain(live.edits),
            },
        }
    return {
        "about": "the Jeffcott rotor page's live rotor (view_models/live_rotor.py, core/rotor_simulator.py, "
        "core/rotor_sweep.py's RevolutionTracker)",
        "cases": cases,
    }


JEFFCOTT_FRAMES = 150  # each trial's run: 2.5 s, tapped at rest (a tap as it changes speed rings at nothing)


def _jeffcott_panels(live, trial, hidden: bool) -> dict:
    """The Jeffcott page's panels on a live rotor: the body and free body (now, and scrubbed back half a second),
    the response at the trial's probe (with and without the theory) and at bearing A's vertical one, the Campbell
    diagram (with and without), the criticals, the strip and the readout."""
    from vib_tutorial.view_models import jeffcott as view

    top = trial.top()

    def body(b) -> dict:
        return {"q": plain(b.q), "phase": b.phase, "peak": b.peak, "rpm": b.rpm,
                "trails": [plain(tr[::10]) for tr in b.trails]}  # fmt: skip

    strip = view.strip(live)
    back = live.t - 0.5
    return {
        "body": body(view.body(live)),
        "body_at": body(view.body(live, back)),
        "at": back,
        "free_body": plain(view.free_body(live, None, None, hidden)),
        "free_body_at": plain(view.free_body(live, None, back, hidden)),
        "response": plain(view.response(live, trial.station, trial.direction, top, False)),
        "response_theory": plain(view.response(live, trial.station, trial.direction, top, True)),
        "response_a_y": plain(view.response(live, 0, "y", top, False)),
        "campbell": plain(view.campbell(live, top, False)),
        "campbell_theory": _campbell_ties(live.system, top, plain(view.campbell(live, top, True))),
        "criticals": plain(view.criticals(live.system, top)),
        "strip": {
            "size": strip.t.size,
            "t": plain(_thin(strip.t, 25)),
            "x": plain(_thin(strip.x, 25)),
            "y": plain(_thin(strip.y, 25)),
            "rpm": plain(_thin(strip.rpm, 25)),
            "edits": plain(strip.edits),
        },
        "readout": view.readout(live, hidden),
    }


def _campbell_ties(system, top: float, view: dict) -> dict:
    """A Campbell view's forward flags, None where the whirl is a tie (a straight-line whirl on anisotropic
    supports, its sign round-off's)."""
    from vib_tutorial.core.rotor_modes import campbell
    from vib_tutorial.view_models.jeffcott import BRANCHES, RPM

    whirl = campbell(system, top / RPM, 81, BRANCHES).whirl
    view["branches_forward"] = [
        [None if abs(w) < 1e-6 else f for f, w in zip(row, wrow)] for row, wrow in zip(view["branches_forward"], whirl)
    ]
    return view


def _balance_script(trial, trial_weights) -> dict:
    """Balancing by hand as the page does it: run up to the trial's speed, read too soon (no reading), read as
    found once steady, then each trial weight in turn (its plane's, the others off), each read after a settle; put
    the correction on and read it a third time. The log's view after each step."""
    from vib_tutorial.core.rotor import PlaneWeight
    from vib_tutorial.course.jeffcott_trials import TWO_PLANES as TWO_PLANES_
    from vib_tutorial.view_models import jeffcott as view
    from vib_tutorial.view_models.live_rotor import LiveRotor

    system = trial.system()
    live = LiveRotor(system, 0.0)
    live.set_ramp(trial.ramp)
    live.set_speed(trial.running_rpm())
    planes = trial.planes
    log = (view.BalanceLog() if planes == 1 else
           view.BalanceLog(tuple(z * system.length for z in TWO_PLANES_), ((0, "x"), (3, "x"))))  # fmt: skip

    def run(frames: int) -> None:
        for _ in range(frames):
            live.advance(1 / 60)

    steps: list[dict] = []

    def read(what: str) -> None:
        got = log.measure(live)
        steps.append({"step": what, "t": live.t, "read": got is not None, "view": plain(view.balancing(log))})

    run(120)
    read("too soon")
    run(300)
    read("as found")
    for plane, w in enumerate(trial_weights):
        found = log.runs[0].weights
        add = tuple(w if i == plane else 0j for i in range(len(log.planes)))
        s = live.system
        weights = [] if None in log.planes else list(s.weights)
        kept_planes = [p for p in s.plane_weights if all(z is None or abs(p.z - z) > 1e-9 for z in log.planes)]
        for z, w0, a in zip(log.planes, found, add):
            if not w0 + a:
                continue
            if z is None:
                weights.append(w0 + a)
            else:
                kept_planes.append(PlaneWeight(z, w0 + a))
        live.set_system(s.with_(weights=tuple(weights), plane_weights=tuple(kept_planes)))
        steps.append({"step": f"trial weight in plane {plane}", "system": plain(live.system)})
        run(90)
        read(f"with the trial weight in plane {plane}")
    add = log.correction()
    assert add is not None, "the runs tell the planes apart"
    balanced = view.corrected(live.system, log, add)
    live.set_system(balanced)
    steps.append({"step": "corrected", "system": plain(balanced)})
    run(90)
    read("corrected")
    return {
        "inputs": {"trial": plain(trial), "trial_weights": plain(list(trial_weights))},
        "outputs": {"steps": steps, "planes": plain(list(log.planes)), "probes": plain(list(log.probes))},
    }


def jeffcott_views() -> dict:
    """`view_models/jeffcott.py`: each trial's rotor run live as the page starts it (`JEFFCOTT_FRAMES` frames,
    tapped once), its state's numbers, every element's boxes (hidden for balancing blind or not), what it rings at
    at rest, and the panels (`_jeffcott_panels`); the boxes edited on the first; and balancing by hand on one plane
    and on two (`_balance_script`)."""
    from vib_tutorial.course.jeffcott_trials import TRIALS
    from vib_tutorial.view_models import jeffcott as view
    from vib_tutorial.view_models.live_rotor import LiveRotor

    by_name = {t.name: t for t in TRIALS}
    runs = [(t.name, t, t.ramp, 0) for t in TRIALS]
    # held at 3000 rpm by 0.75 s, tapped at 1 s: the off-center disk's tilting mode split
    runs.append(("tapped at speed", by_name["Tap it at speed"], 4000.0, 60))
    cases: dict[str, Any] = {}
    for name, trial, ramp, tap in runs:
        system = trial.system()
        hidden = trial.unbalance_angle is not None
        live = LiveRotor(system, 0.0)
        live.set_ramp(ramp)
        live.set_speed(trial.running_rpm())
        for i in range(JEFFCOTT_FRAMES):
            if i == tap:
                live.tap()
            live.advance(1 / 60)
        cases[name] = {
            "inputs": {"trial": plain(trial), "frames": JEFFCOTT_FRAMES, "ramp": ramp, "tap": tap},
            "outputs": {
                "system": plain(system),
                "running_rpm": trial.running_rpm(),
                "top": trial.top(),
                "hidden": hidden,
                "names": view.element_names(system),
                "boxes": [plain(view.element_boxes(system, e, hidden)) for e in range(4)],
                "rest_hz": plain(view.rest_hz(system)),
                **_jeffcott_panels(live, trial, hidden),
            },
        }
    first = TRIALS[0].system()
    cases["edited"] = {
        "inputs": {"system": plain(first), "by": 1.1},
        "outputs": [
            [plain(view.edited(first, e, i, b.value * 1.1)) for i, b in enumerate(view.element_boxes(first, e))]
            for e in range(4)
        ],
    }
    cases["balance on the disk"] = _balance_script(by_name["Balance it by hand"], (complex(100e-6),))
    cases["balance in two planes"] = _balance_script(
        by_name["Two planes"], (50e-6 * cmath.exp(0.5j), 50e-6 * cmath.exp(2.0j))
    )
    return {"about": "the Jeffcott rotor page's views (view_models/jeffcott.py)", "cases": cases}


def jeffcott_problems() -> dict:
    """The Jeffcott rotor page's practice problems (`course/jeffcott_trials.PROBLEMS`, the eleven it keeps)."""
    from vib_tutorial.course.jeffcott_trials import PROBLEMS, JeffcottTrial

    cases = _problems(PROBLEMS, lambda setup: JeffcottTrial(**setup))
    return {"about": "the Jeffcott rotor page's practice problems (course/jeffcott_trials.PROBLEMS)", "cases": cases}


def _stability_views(session, scale) -> dict:
    """Every Rotor stability panel at this moment of a session (`view_models/stability.py`, `jeffcott.py`)."""
    from vib_tutorial.view_models import jeffcott as body_view
    from vib_tutorial.view_models import stability as view

    live = session.live
    top = session.loaded.top()
    sv = view.stability(live, top, True)
    out = {
        "t": live.t,
        "stability": {
            "rpm": plain(sv.rpm),
            "zeta": plain(sv.zeta),
            "hz": plain(sv.hz),
            "stale": [bool(x) for x in sv.stale],
            "theory_rpm": plain(sv.theory_rpm),
            "theory_zeta": plain(sv.theory_zeta),
            "theory_forward": [bool(x) for x in sv.theory_forward[0]] if sv.theory_forward.size else [],
            "onset": sv.onset,
            "stable_again": sv.stable_again,
        },
        "readout": view.readout(live),
        "clock": session.clock(0.5 * live.t),
        "context": session.context(session.loaded.preset),
    }
    for log in (True, False):
        wv = view.waterfall(live, top, log)
        out["waterfall_log" if log else "waterfall_linear"] = {
            "hz": plain(wv.hz),
            "rpm": plain(wv.rpm),
            "t": plain(wv.t),
            "amps": plain(wv.amps[-3:]),
            "heights": plain(wv.heights[-3:]),
            "lines": len(wv.t),
            "reach": wv.reach,
            "tallest": plain(wv.tallest),
        }
    for name, at in (("now", None), ("back", 0.6 * live.t)):
        b = body_view.body(live, at)
        fb = body_view.free_body(live, scale if at is None else None, at)
        out[f"body_{name}"] = {
            "q": plain(b.q[:8]),
            "phase": b.phase,
            "trails": [plain(tr[::EVERY]) for tr in b.trails],
            "trail_rows": len(b.trails[0]),
            "peak": b.peak,
            "rpm": b.rpm,
        }
        out[f"free_body_{name}"] = {
            "arrows": [
                {"name": a.name, "label": a.label, "value": a.value, "role": a.role, "direction": plain(a.direction)}
                for a in fb.arrows
            ],
            "net": {"label": fb.net.label, "value": fb.net.value, "direction": plain(fb.net.direction)},
            "scale": fb.scale,
            "outline": plain(fb.outline),
        }
    st = body_view.strip(live, 5.0)
    out["strip"] = {
        "rows": len(st.t),
        "t": plain(st.t[::EVERY]),
        "x": plain(st.x[::EVERY]),
        "y": plain(st.y[::EVERY]),
        "rpm": plain(st.rpm[::EVERY]),
        "edits": plain(st.edits),
    }
    s = session.system
    out["boxes"] = [
        [
            {
                "label": b.label,
                "unit": b.unit,
                "value": b.value,
                "scale": b.scale,
                "low": b.low,
                "high": b.high,
                "decimals": b.decimals,
            }
            for b in view.element_boxes(s, e)
        ]
        for e in range(len(view.element_names(s)))
    ]
    out["edited"] = [
        [plain(view.edited(s, e, i, 1.5 * b.value + 0.25)) for i, b in enumerate(view.element_boxes(s, e))]
        for e in range(len(view.element_names(s)))
    ]
    out["hand"] = plain(body_view.hand_force(s, complex(0.3, -0.2)))
    return out


def stability() -> dict:
    """Rotor stability's views through scripted sessions (`view_models/stability_session.py`): each trial's state
    and rotor, then sessions that load a trial, run, tap, change a box, push, trip and restart, every panel taken
    at each checkpoint."""
    from vib_tutorial.course import stability_trials as st
    from vib_tutorial.view_models.free_body import ArrowScale
    from vib_tutorial.view_models.stability_session import StabilitySession

    trials = [
        {"setup": plain(t), "system": plain(t.system()), "running_rpm": t.running_rpm(), "top": t.top()}
        for t in st.TRIALS
    ]
    presets = [
        {"preset": p, "system": plain(st.StabilityTrial(preset=p).system()), "top": st.StabilityTrial(preset=p).top()}
        for p in st.PRESETS
    ]
    scripts = {
        "Internal damping: tapped, a box changed, pushed": (
            0,
            [("speed", 300.0), 120, ("tap",), 70, ("edit", 1, 1, 80.0), 20, ("push", 0.3, 0.1), 15, ("let_go",), 70],
        ),
        "A seal's swirl: a preset changed, the speed": (2, [60, ("preset", st.OIL_WHIRL), 90, ("speed", 2000.0), 50]),
        "A shaft stiffer one way: to the trip and restarted": (4, [400, ("restart",), 30]),
        "Partial rub": (5, [130]),
    }
    sessions = {}
    for name, (index, script) in scripts.items():
        session = StabilitySession(st.TRIALS[index])
        state = session.load(st.TRIALS[index])
        scale = ArrowScale(0.9)
        checkpoints = []
        steps = []
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    session.advance(1 / 60)
                checkpoints.append(_stability_views(session, scale))
                steps.append(step)
                continue
            steps.append(list(step))
            if step[0] == "tap":
                session.tap()
            elif step[0] == "edit":
                session.edit(step[1], step[2], step[3])
            elif step[0] == "push":
                session.push(step[1], step[2])
            elif step[0] == "let_go":
                session.let_go()
            elif step[0] == "preset":
                state = session.preset(replace(state, preset=step[1]))
            elif step[0] == "speed":
                state = replace(state, target_rpm=step[1])
                session.set_speed(state)
            elif step[0] == "restart":
                assert session.resume(state), "tripped"
        sessions[name] = {
            "trial": index,
            "script": steps,
            "handled_at": session.handled_at,
            "state_rotor": plain(session.state(session.blank()).rotor),
            "checkpoints": checkpoints,
        }
    return {
        "about": "Rotor stability's state, views and session (course/stability_trials.py, view_models/stability.py, "
        "jeffcott.py, stability_session.py)",
        "trials": trials,
        "presets": presets,
        "sessions": sessions,
    }


# ------------------------------------------------------------------ practice problems

PROBLEM_SEEDS = range(10)  # each problem's questions from these seeds


class Draws:
    """A generator that keeps what it drew, for the Rust to draw the same: `integers(n)` as ["below", n, i],
    `integers(low, high)` as ["below", high − low, i − low], `integers(low, high, size)` as size of ["below", high − low, i − low], `permutation(n)` as ["permutation", n, order],
    `choice(a, k, replace=False)` as ["choice", len(a), picked] (a number a: range(a)), `uniform(low, high, size)` as
    each value's ["uniform", low, high, value]. A problem drawing otherwise fails here, to be added."""

    def __init__(self, seed: int):
        self.rng = np.random.default_rng(seed)
        self.kept: list = []

    def integers(self, n, *more, **options):
        if len(more) == 1 and not options:  # integers(low, high): a draw below high − low, from low
            low, high = int(n), int(more[0])
            i = int(self.rng.integers(low, high))
            self.kept.append(["below", high - low, i - low])
            return i
        if more:  # integers(low, high, size): each of the size draws as a draw below high − low, from low
            assert len(more) == 2 and not options, (
                "only integers(n), integers(low, high) and integers(low, high, size) are recorded"
            )
            low, (high, size) = int(n), more
            values = self.rng.integers(low, high, size)
            self.kept.extend(["below", int(high) - low, int(v) - low] for v in values)
            return values
        assert not options, "only integers(n), integers(low, high) and integers(low, high, size) are recorded"
        i = int(self.rng.integers(n))
        self.kept.append(["below", int(n), i])
        return i

    def uniform(self, low, high, size=None):
        values = self.rng.uniform(low, high, size)
        self.kept.extend(["uniform", float(low), float(high), float(v)] for v in np.ravel(values))
        return values

    def permutation(self, n):
        order = self.rng.permutation(n)
        self.kept.append(["permutation", int(n), [int(k) for k in order]])
        return order

    def choice(self, a, size=None, replace=True):
        assert size is not None and not replace, "only choice(a, k, replace=False) is recorded"
        count = int(a) if isinstance(a, (int, np.integer)) else len(a)  # choice(n, …) picks from range(n)
        picked = self.rng.choice(count, size, replace=False)
        self.kept.append(["choice", count, [int(k) for k in picked]])
        return picked if isinstance(a, (int, np.integer)) else np.asarray(a)[picked]


def _responses(q, digits: int = 12) -> list:
    """Answers to mark: each choice; or the number right, out by each usual slip, the wrong sign, off, and not a
    number (as typed: `repr` of the answer to 12 significant digits, which Rust reads back to the same float, and
    which a last digit's round-off from machine to machine doesn't change)."""
    from vib_tutorial.core.practice import SLIPS

    if q.is_choice:
        return list(range(len(q.choices)))
    a = float(f"{q.answer:.{digits}g}")
    wrong = [a * f for f, _ in SLIPS] + [a / f for f, _ in SLIPS] + [-a, 1.5 * a, 1.01 * a]
    return [repr(a), *(repr(v) for v in wrong), "1,5", "−2×10^3", "abc"]


def _problems(problems, state, digits: int = 12) -> dict:
    """A page's practice problems: for each, the questions `PROBLEM_SEEDS` make, the draws that made them, and
    how `check` marks a set of answers (a spec's goal on its setup and its design). `state` makes the page's state
    from a question's setup; the answers marked are typed to `digits` figures (fewer where an answer comes from an
    eigensolve, whose last digits move with the machine's BLAS)."""
    from vib_tutorial.core.practice import check

    def trial(setup):
        return None if setup is None else plain(state(setup))

    cases = {}
    for problem in problems:
        made = []
        for seed in PROBLEM_SEEDS:
            draws = Draws(seed)
            q = problem.ask(draws)  # type: ignore[arg-type]  # draws as a Generator does
            out = {
                "draws": draws.kept,
                "prompt": q.prompt,
                "answer": plain(q.answer),
                "solution": q.solution,
                "unit": q.unit,
                "choices": list(q.choices),
                "tolerance": q.tolerance,
                "setup": trial(q.setup),
                "predict": q.predict,
                "design": trial(q.design),
                "why": list(q.why),
            }
            if q.is_spec:
                out["goal"] = {
                    which: plain(check(q, state(setup))) for which, setup in (("setup", q.setup), ("design", q.design))
                }
            else:
                out["checks"] = [[r, plain(check(q, r))] for r in _responses(q, digits)]
            made.append(out)
        cases[problem.key] = {"inputs": {"seeds": list(PROBLEM_SEEDS)}, "outputs": made}
    return cases


def sdof_problems() -> dict:
    """The Single oscillator's practice problems (`course/sdof_trials.PROBLEMS`, the damping ones with them)."""
    from vib_tutorial.course.sdof_trials import PROBLEMS
    from vib_tutorial.view_models.sdof import SdofTrial

    cases = _problems(PROBLEMS, lambda setup: SdofTrial("", "", **setup))
    return {"about": "the Single oscillator's practice problems (course/sdof_trials.PROBLEMS)", "cases": cases}


def stability_problems() -> dict:
    """Rotor stability's practice problems (`course/stability_trials.PROBLEMS`, the five from the old rotor page)."""
    from vib_tutorial.course.stability_trials import PROBLEMS, StabilityTrial

    cases = _problems(PROBLEMS, lambda setup: StabilityTrial(**setup))
    return {"about": "Rotor stability's practice problems (course/stability_trials.PROBLEMS)", "cases": cases}


# ------------------------------------------------------------------ Pendulums


def _pendulums() -> dict:
    """Each kind of pendulum, and those reaching the core's other paths: a damped rod pivoted near its center, a
    stiff wire, an inverted pendulum stable on its spring, one leaning over (too weak a spring), and one with none."""
    from vib_tutorial.core.pendulum import Kind, Pendulum

    return {
        "simple": Pendulum(),
        "simple short, damped": Pendulum(length=0.25, zeta=0.05),
        "rod": Pendulum(Kind.ROD, mass=2.0, length=1.2, pivot=0.4),
        "rod near its center, damped": Pendulum(Kind.ROD, length=1.0, pivot=0.05, zeta=0.1),
        "disk on a wire": Pendulum(Kind.TORSION, mass=3.0, length=0.2, spring=4.0, zeta=0.02),
        "inverted, stable": Pendulum(Kind.INVERTED, length=0.5, spring=15.0),
        "inverted, leaning": Pendulum(Kind.INVERTED, length=1.0, spring=6.0),
        "inverted, no spring": Pendulum(Kind.INVERTED, length=1.0, spring=0.0),
        "on the moon": Pendulum(gravity=1.62, length=2.0, mass=0.5),
    }


PENDULUM_AMPLITUDES = (0.0, 0.05, 0.3, 1.0, 1.5, 2.2, 2.8, 3.1)


def _pendulum_case(p) -> dict:
    from vib_tutorial.core import pendulum as core

    grid = np.linspace(-3.5, 3.5, 71)
    energies = [
        float(e) for e in np.linspace(float(np.min(p.potential(grid))), float(np.max(p.potential(grid))), 5)[1:4]
    ]
    props = (
        "inertia arm weight_moment torsion stiffness cubic stable omega0 natural_hz period0 damping equivalent_length"
    ).split()
    out = {name: getattr(p, name) for name in props}
    out["leaning"] = p.leaning()
    out["step_size"] = core.step_size(p)
    out["period"] = [core.period(p, a) if p.stable else math.nan for a in PENDULUM_AMPLITUDES]  # (as the page)
    out["duffing_period"] = [core.duffing_period(p, a) if p.stable else math.nan for a in PENDULUM_AMPLITUDES]
    out["moment"] = p.moment(grid)
    out["potential"] = p.potential(grid)
    out["phase_curve"] = [core.phase_curve(p, e, grid) for e in energies]
    out["orbit"] = [dict(zip(("theta", "omega"), core.orbit(p, e, grid))) for e in energies]
    if p.kind.name == "ROD":
        out["conjugate_pivot"] = core.conjugate_pivot(p.length, p.pivot)
    return {"inputs": {"pendulum": p, "grid": grid, "energies": energies}, "outputs": out}


def _pendulum_rk4(p, state) -> dict:
    from vib_tutorial.core import pendulum as core

    h = core.step_size(p)
    y = core.rk4(p, state, h, 400)
    return {"inputs": {"pendulum": p, "state": list(state), "h": h, "n": 400}, "outputs": {"rows": y[::EVERY]}}


def _live_pendulum(p, script: list) -> dict:
    """A live pendulum run by `script`: frames of 1/60 s (a number: how many), ("hold", θ), ("let_go",),
    ("set", pendulum), ("reset",). Its record, books and the energy view at the end."""
    from vib_tutorial.view_models import live_pendulum as lp

    live = lp.LivePendulum(p)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "hold":
            live.hold(step[1])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "set":
            live.set_pendulum(step[1])
        elif step[0] == "reset":
            live.reset()
    n = live.record.size
    t, y = live.record.t[:n], live.record.y[:n]
    books = {
        name: getattr(live, name)
        for name in "t theta omega ghost ghost_omega held changed_at edits dissipated released changes".split()
    }
    books["stored"] = live.stored
    books["acceleration"] = live.acceleration
    view = lp.energy_view(t, y)
    return {
        "inputs": {"pendulum": p, "script": script},
        "outputs": {
            "record": record(live),
            "books": books,
            "energy": None if view is None else {"rows": view.rows, "residual": view.residual, "text": view.text},
            "ghost_angle": lp.ghost_angle(live.ghost),
        },
    }


def _live_pendulum_scripts() -> dict:
    from vib_tutorial.core.pendulum import Kind, Pendulum

    simple = Pendulum()
    return {
        "plucked from 10°": (simple, [("hold", math.radians(10)), ("let_go",), 120]),
        "from 90°, shortened mid-swing": (
            Pendulum(zeta=0.02),
            [("hold", math.pi / 2), ("let_go",), 40, ("set", Pendulum(length=0.5, zeta=0.02)), 60],
        ),
        "a rod, its pivot moved and gravity changed": (
            Pendulum(Kind.ROD, pivot=0.3),
            [
                ("hold", 0.6),
                ("let_go",),
                30,
                ("set", Pendulum(Kind.ROD, pivot=0.2)),
                10,
                ("set", Pendulum(Kind.ROD, pivot=0.2, gravity=5.0)),
                40,
            ],
        ),
        "a damped disk, grabbed again and reset": (
            Pendulum(Kind.TORSION, length=0.2, spring=4.0, zeta=0.1),
            [
                ("hold", 1.0),
                ("let_go",),
                50,
                ("hold", -0.5),
                5,
                ("let_go",),
                30,
                ("reset",),
                ("hold", 0.2),
                ("let_go",),
                20,
            ],
        ),
        "inverted, its ghost running away": (
            Pendulum(Kind.INVERTED, length=1.0, spring=6.0),
            [("hold", 0.05), ("let_go",), 150],
        ),
    }


def pendulum() -> dict:
    """Pendulums' core (`core/pendulum.py`) and live pendulum (`view_models/live_pendulum.py`): each pendulum's
    properties, periods, moments, orbits and tilted rest; RK4 runs; and live runs scripted through plucks, live
    changes (Jθ' kept), a grab mid-swing and a reset."""
    from vib_tutorial.core.pendulum import Kind, Pendulum

    cases: dict[str, Any] = {name: _pendulum_case(p) for name, p in _pendulums().items()}
    for name, (p, state) in {
        "simple from 120°": (Pendulum(), (2.1, 0.0, 2.1, 0.0)),
        "damped rod spun": (Pendulum(Kind.ROD, pivot=0.25, zeta=0.1), (0.0, 6.0, 0.0, 6.0)),
        "inverted leaning": (Pendulum(Kind.INVERTED, length=1.0, spring=6.0), (0.01, 0.0, 0.01, 0.0)),
        "over the top": (Pendulum(), (0.0, 7.0, 0.0, 7.0)),
    }.items():
        cases[f"rk4: {name}"] = _pendulum_rk4(p, state)
    for name, (p, script) in _live_pendulum_scripts().items():
        cases[f"live: {name}"] = _live_pendulum(p, script)
    return {
        "about": "Pendulums' core and live pendulum, for native/models' pendulum and live_pendulum.",
        "cases": plain(cases),
    }


def pendulum_views() -> dict:
    """Pendulums' views (`view_models/pendulum.py`): each trial's state and pendulum; each pendulum's readout,
    pull, free-body diagram (held and swinging), moment, phase reach and phase plane, and its Period tab's theory;
    then live runs as the page makes them, the swings landed on the Period tab after each change (a reset keeping
    the points), the diagrams on their scales, and the phase plane of the path since the last change."""
    from vib_tutorial.course import pendulum_trials as pt
    from vib_tutorial.view_models import live_pendulum as lp
    from vib_tutorial.view_models import pendulum as view
    from vib_tutorial.view_models.free_body import ArrowScale

    trials = [{"setup": plain(t), "pendulum": plain(view.pendulum(t))} for t in pt.TRIALS]

    def thin(c) -> dict:  # a long curve's every `EVERY`th point
        return {"x": c.x[::EVERY], "y": c.y[::EVERY], "n": c.x.size}

    def phase(v, orbits: bool = True) -> dict:
        out = {"path": thin(v.path), "x_span": v.x_span, "note": v.note}
        return {**out, "orbits": thin(v.orbits), "separatrix": thin(v.separatrix)} if orbits else out

    def moment(v) -> dict:
        return {"moment": thin(v.moment), "tangent": thin(v.tangent), "now": v.now, "x_span": v.x_span}

    pendulums = {**_pendulums(), **{f"trial: {t.name}": view.pendulum(t) for t in pt.TRIALS}}
    states = ((0.3, 1.2, False), (2.0, -0.5, False), (-0.7, 0.0, True))
    cases: dict[str, Any] = {}
    for name, p in pendulums.items():
        cases[name] = {
            "inputs": {"pendulum": plain(p), "states": [list(s) for s in states]},
            "outputs": plain(
                {
                    "info": view.info(p),
                    "pull": [list(view.pull(p, th, om)) for th, om, _ in states],
                    "free_body": [view.free_body(p, th, om, held) for th, om, held in states],
                    "moment": moment(view.moment_view(p, 0.4, 1.1)),
                    "phase_reach": [view.phase_reach(p, a) for a in (0.1, 1.0)],
                    "phase": phase(
                        view.phase_view(p, np.array([0.1, 0.2]), np.array([0.5, -0.3]), view.phase_reach(p, 1.0))
                    ),
                    "period": view.period_view(p, [], [], True),
                }
            ),
        }
    cases["pivot_dragged"] = {
        "inputs": {"cases": [[1.0, 0.3, 0.1], [1.0, 0.3, 0.5], [2.0, 0.1, -0.2]]},
        "outputs": [view.pivot_dragged(*c) for c in [[1.0, 0.3, 0.1], [1.0, 0.3, 0.5], [2.0, 0.1, -0.2]]],
    }
    cases["longer"] = {
        "inputs": {"cases": [[2.1, 2.0], [2.0, 2.0], [2.00000001, 2.0], [1.9, 2.0]]},
        "outputs": [view.longer(a, b) for a, b in [[2.1, 2.0], [2.0, 2.0], [2.00000001, 2.0], [1.9, 2.0]]],
    }

    from vib_tutorial.core.pendulum import Kind, Pendulum

    scripts = {
        "from 120°, damped, then shortened": (
            Pendulum(zeta=0.01),
            [("hold", math.radians(120)), ("let_go",), 700, ("set", Pendulum(length=0.5, zeta=0.01)), 500],
        ),
        "a rod's pivot moved, reset, plucked again": (
            Pendulum(Kind.ROD),
            [
                ("hold", 0.5),
                ("let_go",),
                400,
                ("set", Pendulum(Kind.ROD, pivot=0.2)),
                400,
                ("reset",),
                ("hold", 0.3),
                10,
                ("let_go",),
                400,
            ],
        ),
        "a disk twisted, held again mid-swing": (
            Pendulum(Kind.TORSION, length=0.1, spring=0.5),
            [("hold", 2.0), ("let_go",), 200, ("hold", 1.0), 5, ("let_go",), 200],
        ),
        "inverted, on a weaker spring": (
            Pendulum(Kind.INVERTED, spring=9.0, zeta=0.1),
            [("hold", math.radians(1)), ("let_go",), 240],
        ),
    }
    for name, (p, script) in scripts.items():
        live = lp.LivePendulum(p)
        recorder = view.PeriodRecorder()
        arrows, pulls = ArrowScale(room=1.0), ArrowScale(room=1.0)
        checkpoints = []
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
                    t, y = live.since_change()
                    if live.held is None:
                        recorder.update(t, y[:, 0], live.changed_at, view.key(live.pendulum))
                    fb = view.free_body(
                        live.pendulum, live.theta, live.omega, live.held is not None, arrows, pulls, live.t
                    )
                key = view.key(live.pendulum)
                t, y = live.record.window(30.0)
                keep = t >= live.changed_at
                checkpoints.append(
                    plain(
                        {
                            "t": live.t,
                            "landed": len(recorder.points),
                            "period": view.period_view(
                                live.pendulum, recorder.current(key), recorder.earlier(key), False
                            ),
                            "free_body": fb,
                            "phase": phase(view.phase_view(live.pendulum, y[keep, 0], y[keep, 1], 1.0), orbits=False),
                        }
                    )
                )
            elif step[0] == "hold":
                live.hold(step[1])
            elif step[0] == "let_go":
                live.let_go()
            elif step[0] == "set":
                live.set_pendulum(step[1])
            elif step[0] == "reset":
                live.reset()
                recorder.restart()
        cases[f"live: {name}"] = {
            "inputs": {"pendulum": plain(p), "script": plain(script)},
            "outputs": {"checkpoints": checkpoints},
        }
    return {"about": "Pendulums' views, for native/models' pendulum_views.", "cases": cases, "trials": trials}


def pendulum_problems() -> dict:
    """Pendulums' practice problems (`course/pendulum_trials.PROBLEMS`)."""
    from vib_tutorial.course.pendulum_trials import PROBLEMS
    from vib_tutorial.view_models.pendulum import PendulumTrial

    def state(setup):
        return PendulumTrial("", "", **setup)

    cases = _problems(PROBLEMS, state)
    return {"about": "Pendulums' practice problems (course/pendulum_trials.PROBLEMS)", "cases": cases}


# ------------------------------------------------------------------ Vibration isolation


def _isolators() -> dict:
    """Each kind of mount, and those reaching the core's other paths: a relaxation mount with no damper, a heavy
    block, undamped mounts, two stages on a light intermediate mass, a stiff mount run slow."""
    from vib_tutorial.core.isolation import Isolator, Mount

    return {
        "spring + damper": Isolator(),
        "relaxation": Isolator(mount=Mount.RELAXATION, zeta=0.2),
        "relaxation, no damper": Isolator(mount=Mount.RELAXATION, zeta=0.0),
        "two stages": Isolator(mount=Mount.TWO_STAGE),
        "two stages, light, damped": Isolator(mount=Mount.TWO_STAGE, stage_mass=0.1, zeta=0.15),
        "a block bolted on": Isolator(block=150.0, zeta=0.1),
        "undamped": Isolator(zeta=0.0, deflection=0.002),
        "stiff, slow": Isolator(mass=20.0, rpm=300.0, deflection=0.0004, zeta=0.3, unbalance=0.002),
    }


def _complex(values) -> dict:
    a = np.asarray(values, dtype=complex)
    return {"re": a.real, "im": a.imag}


def _isolator_case(iso) -> dict:
    from vib_tutorial.core import isolation as core

    freqs = iso.natural_hz * np.geomspace(0.1, 10.0, 40)  # not at 1: undamped, T is infinite there
    H, T = iso.response(freqs)
    live = core.live_system(iso)
    out = {name: getattr(iso, name) for name in "total stiffness damping natural_hz speed_hz".split()}
    out["force_at"] = iso.force_at(iso.speed_hz)
    out["held_stage"] = iso.held_stage(0.003)
    out["receptance"] = _complex(H)
    out["transmissibility"] = _complex(T)
    out["peak_transmissibility"] = iso.peak_transmissibility()
    out["at_speed"] = list(iso.at_speed())
    out["live_system"] = {"A": live.A, "B": live.B, "D": live.D, "E": live.E, "velocity": live.velocity}
    out["held"] = core.held(iso, 0.002, -0.0005)
    return {"inputs": {"isolator": iso, "freqs": freqs}, "outputs": out}


def _carries() -> dict:
    """`carry` between kinds and masses, from a state of the old kind's size."""
    from vib_tutorial.core.isolation import Isolator, Mount

    v, r, t = Isolator(), Isolator(mount=Mount.RELAXATION, zeta=0.2), Isolator(mount=Mount.TWO_STAGE)
    z = {
        Mount.VISCOUS: [0.002, -0.05],
        Mount.RELAXATION: [0.002, -0.05, 0.001],
        Mount.TWO_STAGE: [0.002, 0.0007, -0.05, 0.02],
    }
    pairs = {
        "heavier": (v, replace(v, mass=150.0)),
        "lighter": (v, replace(v, mass=60.0)),
        "a damper put in": (v, r),
        "a relaxation kept, a block": (r, replace(r, block=40.0)),
        "a second stage put in": (v, t),
        "a second stage kept, its mass changed": (t, replace(t, stage_mass=0.8, mass=120.0)),
        "back to one stage": (t, v),
    }
    from vib_tutorial.core.isolation import carry

    return {
        name: {
            "inputs": {"old": old, "new": new, "z": z[old.mount], "g": 0.0003},
            "outputs": {"z": carry(old, new, np.array(z[old.mount]), 0.0003)},
        }
        for name, (old, new) in pairs.items()
    }


def _live_isolation(iso, shaking: int, script: list) -> dict:
    """A live isolator run by `script`: frames of 1/60 s (a number: how many), ("set", isolator), ("speed", rpm,
    seconds), ("shake", which), ("hold", x), ("let_go",), ("reset",). Its record, books, step, dwell, turns by
    speed and free-body diagram at the end."""
    from vib_tutorial.view_models import live_isolation as li

    live = li.LiveIsolation(iso, shaking)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "set":
            live.set_isolator(step[1])
        elif step[0] == "speed":
            live.set_speed(step[1], step[2])
        elif step[0] == "shake":
            live.set_shaking(step[1])
        elif step[0] == "hold":
            live.hold(step[1])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "reset":
            live.reset()
    n = live.record.size
    t, y = live.record.t[:n], live.record.y[:n]
    books = {name: getattr(live, name) for name in "t z omega phase target rate held_at changed_at edits".split()}
    books["ramping"] = live.ramping
    books["step_size"] = live.step_size()
    books["floor_force"] = live.floor_force()
    m = li.dwell(live)
    rpm, peak = li.by_speed(t, y[:, li.COL["speed"]], y[:, li.COL["phase"]], y[:, li.COL["floor"]])
    fb = li.free_body(live)
    arrows = [
        {"name": a.name, "label": a.label, "value": a.value, "role": a.role, "symbol": a.symbol}
        for a in (*fb.arrows, fb.net, *fb.aside)
    ]
    return {
        "inputs": {"isolator": iso, "shaking": shaking, "script": script},
        "outputs": {
            "record": record(live),
            "books": books,
            "dwell": None
            if m is None
            else {"freq_hz": m.freq_hz, "re": m.response.real, "im": m.response.imag, "steady": m.steady},
            "by_speed": {"rpm": rpm, "peak": peak},
            "free_body": {"arrows": arrows, "scale": fb.scale, "aside_scale": fb.aside_scale},
        },
    }


def _live_isolation_scripts() -> dict:
    from vib_tutorial.core.isolation import Isolator, Mount
    from vib_tutorial.view_models.live_isolation import FLOOR, MACHINE

    iso = Isolator()
    relax = Isolator(mount=Mount.RELAXATION, zeta=0.2)
    return {
        "run at speed until a dwell lands": (iso, MACHINE, [240]),
        "run up from rest through resonance": (iso, MACHINE, [("speed", 0.0, 0.0), 10, ("speed", 1500.0, 2.0), 150]),
        "the floor shaking, a heavier machine mid-run": (
            iso,
            FLOOR,
            [60, ("set", replace(iso, mass=180.0)), 60],
        ),
        "plucked, stopped, then switched to the floor": (
            replace(iso, rpm=0.0),
            MACHINE,
            [("hold", 0.003), 5, ("let_go",), 40, ("shake", FLOOR), ("speed", 600.0, 0.0), 40],
        ),
        "relaxation, its damper taken out and put back": (
            relax,
            MACHINE,
            [40, ("set", replace(relax, zeta=0.0)), 20, ("set", relax), 40],
        ),
        "a second stage put in while held, then run down": (
            iso,
            MACHINE,
            [
                30,
                ("hold", -0.001),
                ("set", replace(iso, mount=Mount.TWO_STAGE)),
                ("let_go",),
                30,
                ("speed", 300.0, 0.5),
                40,
            ],
        ),
        "two stages under the floor, reset, run again": (
            Isolator(mount=Mount.TWO_STAGE, stage_mass=0.2, zeta=0.1),
            FLOOR,
            [50, ("reset",), 30],
        ),
    }


def isolation() -> dict:
    """Vibration isolation's core (`core/isolation.py`) and live isolator (`view_models/live_isolation.py`): each
    isolator's stiffness, response, peak and live state space; `carry` across kinds and masses; `deflection_for`;
    and live runs scripted through dwells, ramps, live changes, a pluck, a switch of what shakes and a reset."""
    from vib_tutorial.core.isolation import deflection_for

    cases: dict[str, Any] = {name: _isolator_case(iso) for name, iso in _isolators().items()}
    for name, case in _carries().items():
        cases[f"carry: {name}"] = case
    pairs = [(25.0, 0.9), (10.0, 0.5), (50.0, 0.99), (4.0, 0.2)]
    cases["deflection_for"] = {
        "inputs": {"pairs": pairs},
        "outputs": {"deflection": [deflection_for(f, i) for f, i in pairs]},
    }
    for name, (iso, shaking, script) in _live_isolation_scripts().items():
        cases[f"live: {name}"] = _live_isolation(iso, shaking, script)
    return {
        "about": "Vibration isolation's core and live isolator, for native/models' isolation and live_isolation.",
        "cases": plain(cases),
    }


def isolation_views() -> dict:
    """Vibration isolation's views (`view_models/isolation.py`): each trial's state and isolator; for each state, the
    mounts' info, the steady readouts both ways, the design notes, the chart, a sweep's speeds, and the
    Transmissibility and Floor force tabs from made-up points and turns, with and without the theory; then live
    runs as the page makes them, the dwells landed on the Transmissibility tab and the turns built on the Floor
    force tab."""
    from vib_tutorial.core.isolation import Mount
    from vib_tutorial.course import isolation_trials as it
    from vib_tutorial.view_models import isolation as view
    from vib_tutorial.view_models import live_isolation as li
    from vib_tutorial.view_models.recorder import Point, Recorder

    trials = [{"setup": plain(t), "isolator": plain(view.isolator(t))} for t in it.TRIALS]
    states = {
        "opening": view.IsolationTrial("", ""),
        **{f"trial: {t.name}": t for t in it.TRIALS},
        "undamped, slow": view.IsolationTrial("", "", zeta=0.0, rpm=300.0),
        "two stages, the floor shaking": view.IsolationTrial(
            "", "", mount=Mount.TWO_STAGE, shaking=li.FLOOR, rpm=900.0
        ),
    }

    def made_up_points(state) -> list:
        now = view.key(state)
        other = replace(now, deflection=0.002)
        fn = view.isolator(state).natural_hz
        return [
            Point(3.0 * fn, 0.11 + 0.01j, (now, li.MACHINE)),
            Point(0.5 * fn, 1.3 - 0.2j, (now, li.MACHINE)),
            Point(2.0 * fn, 0.33 + 0.0j, (now, li.FLOOR)),
            Point(10.0, 0.7j, (other, li.MACHINE)),
            Point(5.0, 2.0, (other, li.FLOOR)),
        ]

    rpm = np.array([200.0, 400.0, 420.0, 800.0, 1500.0])
    peaks = np.array([10.0, 90.0, 111.0, 40.0, 23.0])
    cases: dict[str, Any] = {}
    for name, state in states.items():
        iso = view.isolator(state)
        points = made_up_points(state)
        cases[name] = {
            "inputs": {
                "state": plain(state),
                "points": plain([[p.freq_hz, p.response.real, p.response.imag, p.key[0], p.key[1]] for p in points]),
                "rpm": plain(rpm),
                "peaks": plain(peaks),
            },
            "outputs": plain(
                {
                    "mount_info": view.mount_info(iso),
                    "steady_note": [view.steady_note(iso, T, s) for T in (0.09, 3.86) for s in (li.MACHINE, li.FLOOR)],
                    "design_note": [view.design_note(iso, x) for x in (0.9, 0.5, 0.99, 1.0)],
                    "chart": view.chart(iso),
                    "sweep_speeds": list(view.sweep_speeds(state)),
                    "t_view": [view.t_view(state, p, th) for p, th in ((points, False), (points, True), ([], False))],
                    "force_view": [
                        view.force_view(state, r, k, th)
                        for r, k, th in ((rpm, peaks, False), (rpm, peaks, True), (np.empty(0), np.empty(0), True))
                    ],
                }
            ),
        }

    scripts = {
        "a dwell at speed, then softer mounts": (
            view.IsolationTrial("", ""),
            [300, ("set", {"deflection_mm": 8.0}), 300],
        ),
        "a run up, then the floor shaking": (
            view.IsolationTrial("", "", tab=view.TAB_FORCE),
            [("speed", 0.0, 0.0), 5, ("speed", 1500.0, 2.0), 200, ("shake", li.FLOOR), 300],
        ),
    }
    for name, (state, script) in scripts.items():
        live = li.LiveIsolation(view.isolator(state), state.shaking)
        recorder = Recorder()
        checkpoints = []
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
                    m = li.dwell(live)
                    if m is not None:
                        recorder.land(m, (view.key(state), live.shaking))
                n = live.record.size
                t, y = live.record.t[:n], live.record.y[:n]
                column = "floor" if live.shaking == li.MACHINE else "x"
                r, k = li.by_speed(t, y[:, li.COL["speed"]], y[:, li.COL["phase"]], y[:, li.COL[column]])
                checkpoints.append(
                    plain(
                        {
                            "t": live.t,
                            "landed": len(recorder.points),
                            "t_view": view.t_view(state, recorder.points, True),
                            "force_view": view.force_view(state, r, k, True),
                        }
                    )
                )
            elif step[0] == "set":
                state = replace(state, **step[1])
                live.set_isolator(view.isolator(state))
            elif step[0] == "speed":
                live.set_speed(step[1], step[2])
                state = replace(state, rpm=step[1])
            elif step[0] == "shake":
                live.set_shaking(step[1])
                state = replace(state, shaking=step[1])
        cases[f"live: {name}"] = {
            "inputs": {"state": plain(scripts[name][0]), "script": plain(script)},
            "outputs": {"checkpoints": checkpoints},
        }
    return {
        "about": "Vibration isolation's views, for native/models' isolation_views.",
        "cases": cases,
        "trials": trials,
    }


def isolation_problems() -> dict:
    """Vibration isolation's practice problems (`course/isolation_trials.PROBLEMS`)."""
    from vib_tutorial.course.isolation_trials import PROBLEMS
    from vib_tutorial.view_models.isolation import IsolationTrial

    def state(setup):
        return IsolationTrial("", "", **setup)

    return {
        "about": "Vibration isolation's practice problems (course/isolation_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, state),
    }


# ------------------------------------------------------------------ Forcing an oscillator


def _oscillators() -> dict:
    """Below, at and above critical damping, and undamped."""
    from vib_tutorial.core.sdof import Oscillator

    return {
        "light": Oscillator(),
        "damped": Oscillator(2.0, 900.0, 12.0),
        "critical": Oscillator(1.0, 400.0, 40.0),
        "overdamped": Oscillator(1.0, 400.0, 100.0),
        "undamped": Oscillator(1.0, 400.0, 0.0),
    }


def _forcing_core() -> dict:
    """The pulses and waves themselves, the closed-form responses, the pulse spectrum, the step's shape, each wave's
    series and the steady state each makes (`core/transient.py`, `core/periodic.py`, `core/sdof.py`)."""
    from vib_tutorial.core import periodic, sdof, transient
    from vib_tutorial.core.periodic import Forcing, Wave
    from vib_tutorial.core.transient import Pulse, PulseKind

    cases: dict[str, Any] = {}
    t = np.linspace(-0.05, 0.4, 37)
    for kind in PulseKind:
        p = Pulse(kind, 1.5, 0.12)
        cases[f"pulse: {kind.name}"] = {
            "inputs": {"pulse": p, "t": t},
            "outputs": {"force": p.force(t), "impulse": p.impulse(), "has_duration": p.has_duration},
        }
    ratios = np.geomspace(0.05, 4.0, 12)
    for kind in (PulseKind.RECTANGLE, PulseKind.HALF_SINE, PulseKind.RAMP):
        cases[f"peak_ratio: {kind.name}"] = {
            "inputs": {"kind": kind.name, "zetas": [0.0, 0.05, 0.3], "ratios": ratios},
            "outputs": {
                "peak": [transient.peak_ratio(z, kind, ratios) for z in (0.0, 0.05, 0.3)],
                "undamped": [transient.peak_ratio_undamped(kind, r) for r in ratios]
                if kind is not PulseKind.HALF_SINE
                else None,
            },
        }
    times = np.linspace(-0.1, 1.5, 41)
    for name, osc in _oscillators().items():
        m = transient.step_metrics(osc)
        cases[f"oscillator: {name}"] = {
            "inputs": {"osc": osc, "t": times},
            "outputs": {
                "impulse_response": sdof.impulse_response(osc, times),
                "step_response": sdof.step_response(osc, times),
                "step_overshoot": sdof.step_overshoot(osc),
                "step_metrics": m,
            },
        }
    osc = sdof.Oscillator(1.0, 400.0, 6.0)
    tp = np.linspace(-0.3, 2.2, 53)
    for wave in Wave:
        fo = Forcing(wave, 1.5, 1.3, 0.3)
        cases[f"wave: {wave.name}"] = {
            "inputs": {"forcing": fo, "osc": osc, "t": tp, "harmonics": 9},
            "outputs": {
                "force": fo.force(tp),
                "coefficients": fo.coefficients(9),
                "response": periodic.response_coefficients(osc, fo, 9),
                "steady": periodic.periodic_steady(osc, fo, tp),
            },
        }
    undamped = sdof.Oscillator(1.0, 400.0, 0.0)
    fo = Forcing(Wave.SQUARE, 1.0, undamped.natural_hz / 3)  # its 3rd harmonic on f_n: no steady state
    cases["wave: on resonance, undamped"] = {
        "inputs": {"forcing": fo, "osc": undamped, "t": tp},
        "outputs": {"steady": periodic.periodic_steady(undamped, fo, tp)},
    }
    return cases


def _settled(values) -> np.ndarray:
    """A complex array with each real or imaginary part under 1e-9 of its largest value set to 0: a part that is
    zero in exact arithmetic (a square wave's harmonics are sines) is round-off, which differs by machine."""
    a = np.asarray(values, dtype=complex)
    tiny = 1e-9 * float(np.max(np.abs(a), initial=0.0))
    return np.where(np.abs(a.real) < tiny, 0.0, a.real) + 1j * np.where(np.abs(a.imag) < tiny, 0.0, a.imag)


def _live_forcing(osc, script: list) -> dict:
    """A live forced mass run by `script`: frames of 1/60 s (a number: how many), ("apply", kind, amplitude,
    duration), ("release",), ("wave", None) or ("wave", wave, amplitude, freq_hz, duty), ("params", m, k, c),
    ("hold", x), ("let_go",), ("reset",). Its record, books, pushes and each one's peak, the harmonics and the
    convolution now and 0.3 s before."""
    from vib_tutorial.core.periodic import Forcing, Wave
    from vib_tutorial.core.sdof import Oscillator
    from vib_tutorial.core.transient import Pulse, PulseKind
    from vib_tutorial.view_models import live_forcing as lf

    live = lf.LiveForcing(osc=osc)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "apply":
            live.apply(Pulse(PulseKind[step[1]], step[2], step[3]))
        elif step[0] == "release":
            live.release()
        elif step[0] == "wave":
            live.set_wave(None if step[1] is None else Forcing(Wave[step[1]], step[2], step[3], step[4]))
        elif step[0] == "params":
            live.set_params(Oscillator(step[1], step[2], step[3]))
        elif step[0] == "hold":
            live.hold(step[1])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "reset":
            live.reset()
    books = {name: getattr(live, name) for name in "t z wave_start held_at since changed_at edits".split()}
    books["hits"] = [list(h) for h in live.hits]
    books["step_size"] = live.step_size()
    books["force_now"] = live.force_now()
    books["holding"] = live.holding()
    pushes = []
    for p in live.pushes:
        peak = lf.pulse_peak(live, p)
        pushes.append(
            {
                "start": p.start,
                "end": p.end,
                "finish": p.finish,
                "quiet": p.quiet,
                "alone": p.alone,
                "peak": None if peak is None else {"ratio": peak.ratio, "peak": peak.peak, "zeta": peak.zeta},
            }
        )
    harm = {}
    for count in (5, 12):
        h = lf.harmonics(live, count)
        harm[str(count)] = (
            None if h is None else {"force": _settled(h.force), "response": _settled(h.response), "steady": h.steady}
        )
    conv = {}
    for name, at in (("now", None), ("before", live.t - 0.3)):
        c = lf.convolution(live, at)
        conv[name] = (
            None
            if c is None
            else {
                "size": c.tau.size,
                "tau": c.tau[::EVERY],
                "force": c.force[::EVERY],
                "h": c.h[::EVERY],
                "product": c.product[::EVERY],
                "hits": [list(h) for h in c.hits],
                "area": c.area,
                "x": c.x,
                "since": c.since,
                "at": c.at,
            }
        )
    return {
        "inputs": {"osc": osc, "script": script},
        "outputs": {"record": record(live), "books": books, "pushes": pushes, "harmonics": harm, "convolution": conv},
    }


def _live_forcing_scripts() -> dict:
    from vib_tutorial.core.sdof import Oscillator

    light, damped = Oscillator(), Oscillator(1.0, 400.0, 8.0)
    return {
        "a hit, then a second on its motion": (
            light,
            [("apply", "IMPULSE", 0.05, 0.1), 40, ("apply", "IMPULSE", 0.05, 0.1), 60],
        ),
        "a push held, then let go": (light, [("apply", "STEP", 1.0, 0.1), 90, ("release",), 60]),
        "a ramp held to its peak": (damped, [("apply", "RAMP", 2.0, 0.3), 120]),
        "a rectangular pulse from rest lands its peak": (light, [("apply", "RECTANGLE", 1.0, 0.08), 100]),
        "a half-sine pulse, then a stiffer spring": (
            light,
            [("apply", "HALF_SINE", 1.0, 0.2), 60, ("params", 1.0, 900.0, 2.0), 60],
        ),
        "a square wave until steady": (damped, [("wave", "SQUARE", 1.0, 1.0, 0.25), 240]),
        "hammer blows": (damped, [("wave", "IMPULSES", 0.02, 2.0, 0.25), 200]),
        "rectangular pulses, faster mid-run, then stopped": (
            damped,
            [("wave", "PULSES", 1.0, 2.0, 0.3), 60, ("wave", "PULSES", 1.0, 3.0, 0.3), 60, ("wave", None), 30],
        ),
        "a sawtooth switched to a triangle, a pulse on it": (
            damped,
            [
                ("wave", "SAWTOOTH", 1.0, 1.5, 0.25),
                50,
                ("wave", "TRIANGLE", 1.0, 1.5, 0.25),
                20,
                ("apply", "RECTANGLE", 0.5, 0.05),
                50,
            ],
        ),
        "plucked, a heavier mass, a lighter, reset, a rectified sine": (
            light,
            [
                ("hold", 0.01),
                5,
                ("let_go",),
                30,
                ("params", 2.0, 400.0, 2.0),
                30,
                ("params", 0.5, 400.0, 2.0),
                20,
                ("reset",),
                ("wave", "RECTIFIED", 1.0, 2.0, 0.25),
                60,
            ],
        ),
    }


def forcing() -> dict:
    """Forcing an oscillator's core (pulses, waves, closed forms, the pulse spectrum, the series and steady state)
    and live forced mass (`view_models/live_forcing.py`), scripted through hits, pushes, pulses, waves, live
    changes, a pluck and a reset."""
    cases = _forcing_core()
    for name, (osc, script) in _live_forcing_scripts().items():
        cases[f"live: {name}"] = _live_forcing(osc, script)
    return {
        "about": "Forcing an oscillator's core and live forced mass, for native/models' transient, periodic and "
        "live_forcing.",
        "cases": plain(cases),
    }


def _forcing_state(setup: dict):
    from vib_tutorial.view_models.forcing import ForcingTrial

    return ForcingTrial("", "", **setup)


def forcing_views() -> dict:
    """Forcing an oscillator's views (`view_models/forcing.py`): for each state (the opening one, each trial's, an
    overdamped and an undamped oscillator), the oscillator's info, the wave's frequency, the Pulse spectrum from
    made-up peaks and the Harmonics tab with no harmonics, unsteady ones and made-up steady ones, with and without
    the theory; and live runs as the page makes them (a trial's start, then changes), at each checkpoint the drive
    note, the Convolution tab, the Harmonics tab and the Pulse spectrum from the peaks landed."""
    from vib_tutorial.core.transient import PulseKind
    from vib_tutorial.course import forcing_trials as ft
    from vib_tutorial.view_models import forcing as view
    from vib_tutorial.view_models import live_forcing as lf

    states = {
        "opening": view.ForcingTrial("", ""),
        **{f"trial: {t.name}": t for t in ft.TRIALS},
        "overdamped, pulses": view.ForcingTrial("", "", damping=60.0, wave=view.Wave.PULSES, duty=0.4),
        "undamped, tuned": view.ForcingTrial("", "", damping=0.0, tune=5, harmonics=9),
    }

    def made_up_peaks(zeta: float) -> list:
        return [
            lf.PulsePeak(PulseKind.RECTANGLE, 0.3, 1.6, zeta),
            lf.PulsePeak(PulseKind.HALF_SINE, 0.8, 1.65, zeta),
            lf.PulsePeak(PulseKind.RAMP, 2.75, 1.06, zeta),
            lf.PulsePeak(PulseKind.RECTANGLE, 0.5, 1.9, zeta + 0.1),  # another damping's: not shown
            lf.PulsePeak(PulseKind.RECTANGLE, 1.2, 1.85, zeta),
        ]

    def made_up_harmonics(wave, count: int, steady: bool):
        j = np.arange(count + 1)
        force = wave.coefficients(count) * (1 + 0.01j)
        response = (0.002 / (1 + j)) * np.exp(-0.3j * j)
        return lf.Harmonics(wave.freq_hz, force, response, steady)

    cases: dict[str, Any] = {}
    for name, state in states.items():
        osc = view.oscillator(state)
        wave = view.forcing(state)
        peaks = made_up_peaks(osc.zeta)
        cases[name] = {
            "inputs": {"state": plain(state)},
            "outputs": plain(
                {
                    "info": view.info(osc),
                    "wave_hz": view.wave_hz(state),
                    "pulse_view": [
                        view.pulse_view(p, osc.zeta, th) for p, th in ((peaks, False), (peaks, True), ([], True))
                    ],
                    "harmonics_view": [
                        view.harmonics_view(h, osc, wave, state.harmonics, th)
                        for h, th in (
                            (None, False),
                            (None, True),
                            (made_up_harmonics(wave, state.harmonics, False), True),
                            (made_up_harmonics(wave, state.harmonics, True), False),
                            (made_up_harmonics(wave, state.harmonics, True), True),
                        )
                    ],
                    "conv_view": view.conv_view(None, osc),
                }
            ),
        }

    scripts = {
        "A blow, a second, then held": (
            "A blow",
            [40, ("apply",), 30, ("hold", 0.002), 5],
        ),
        "A step held, then let go": ("A step", [60, ("release",), 40]),
        "A pulse half a period long lands its peak": ("A pulse half a period long", [80]),
        "A slow ramp, a stiffer spring": ("A slow ramp", [40, ("set", {"stiffness": 900.0}), 40]),
    }
    for t in ft.TRIALS:
        if t.start != view.WAVE:
            continue
        scripts[f"{t.name}: until steady"] = (t.name, [240])
    by_name = {t.name: t for t in ft.TRIALS}
    for name, (trial, script) in scripts.items():
        state = by_name[trial]
        live = lf.LiveForcing(osc=view.oscillator(state))
        landed: list = []
        pending: list = []

        def start(state=state, live=live, pending=pending):
            if state.start == view.APPLY:
                pending.append(live.apply(view.pulse(state)))
            elif state.start == view.WAVE:
                live.set_wave(view.forcing(state))

        start()
        checkpoints = []
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
                    for push in list(pending):
                        peak = lf.pulse_peak(live, push)
                        if peak is not None:
                            landed.append(peak)
                            pending.remove(push)
                osc = live.osc
                checkpoints.append(
                    plain(
                        {
                            "t": live.t,
                            "drive_note": view.drive_note(live),
                            "conv_view": view.conv_view(lf.convolution(live), osc),
                            "harmonics_view": view.harmonics_view(
                                lf.harmonics(live, state.harmonics), osc, view.forcing(state), state.harmonics, True
                            ),
                            "pulse_view": view.pulse_view(landed, osc.zeta, True),
                        }
                    )
                )
            elif step[0] == "apply":
                pending.append(live.apply(view.pulse(state)))
            elif step[0] == "release":
                live.release()
            elif step[0] == "hold":
                live.hold(step[1])
            elif step[0] == "set":
                state = replace(state, **step[1])
                live.set_params(view.oscillator(state))
        cases[f"live: {name}"] = {
            "inputs": {"trial": trial, "state": plain(by_name[trial]), "script": plain(script)},
            "outputs": {"checkpoints": checkpoints},
        }
    return {"about": "Forcing an oscillator's views, for native/models' forcing_views.", "cases": cases}


def forcing_problems() -> dict:
    """Forcing an oscillator's practice problems (`course/forcing_trials.PROBLEMS`)."""
    from vib_tutorial.course.forcing_trials import PROBLEMS

    return {
        "about": "Forcing an oscillator's practice problems (course/forcing_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, _forcing_state),
    }


# ------------------------------------------------------------------ Deriving the equations


def _disc_blocks() -> dict:
    """The disc on the block, and those reaching the core's other paths: a ring, a slider, no friction, a light disc
    on a grippy floor, and stiff springs."""
    from vib_tutorial.core.disc_block import DiscBlock, Shape

    return {
        "a disc": DiscBlock(),
        "a ring": DiscBlock(shape=Shape.RING, radius=0.2),
        "a slider": DiscBlock(shape=Shape.SLIDER),
        "no friction": DiscBlock(friction=0.0, c1=0.0, c2=0.0),
        "a light disc, a grippy floor": DiscBlock(disc=0.2, friction=0.3, k2=50.0),
        "stiff": DiscBlock(k1=4000.0, k2=3000.0, c1=4.0, friction=0.05),
    }


def _disc_case(p) -> dict:
    from vib_tutorial.core import disc_block as db

    z = np.array([0.01, -0.02, 0.05, 0.1])
    out: dict[str, Any] = {name: getattr(p, name) for name in "spin inertia normal sliding".split()}
    for c in db.Coordinates:
        M, C, K = p.matrices(c)
        out[f"matrices {c.name}"] = {"M": M, "C": C, "K": K}
    out["energies"] = [float(e) for e in p.energies(*z)]
    out["frequencies"] = p.frequencies()
    f, shapes = p.modes()
    out["modes"] = {"frequencies": f, "shapes": shapes}
    out["separate_frequencies"] = list(p.separate_frequencies())
    out["accelerations sliding"] = list(db.accelerations(p, z, -p.sliding, False))
    out["accelerations stuck"] = list(db.accelerations(p, z, 0.0, True))
    out["contact"] = db.contact(p, 1.5)
    out["pull"] = db.pull(p, z)
    steps = db.Steps(p, np.array([0.02, -0.01, 0.0, 0.0]))
    out["step_size"] = steps.step_size()
    runs = []
    for duration in (0.3, 0.7, 1 / 60):
        ts, zs, forces, lost, heat = steps.advance(duration)
        runs.append(
            {"t": ts[::EVERY], "z": zs[::EVERY], "force": forces[::EVERY], "lost": lost[::EVERY], "heat": heat[::EVERY]}
        )
    out["steps"] = {
        "runs": runs,
        "z": steps.z,
        "t": steps.t,
        "stuck": steps.stuck,
        "way": steps.way,
        "dissipated": steps.dissipated,
        "heat": steps.heat,
    }
    return {"inputs": {"system": p, "z": z}, "outputs": out}


def _double_pendulums() -> dict:
    from vib_tutorial.core.double_pendulum import DoublePendulum

    return {
        "even": DoublePendulum(),
        "a heavy upper bob, a long lower rod": DoublePendulum(upper=3.0, lower=0.5, lower_length=1.2),
        "damped joints": DoublePendulum(pivot_damping=0.05, elbow_damping=0.02),
        "on the moon": DoublePendulum(gravity=1.62, upper_length=0.3),
    }


def _double_pendulum_case(p) -> dict:
    from vib_tutorial.core import double_pendulum as dp

    state = (0.4, -0.7, 0.3, 1.1)
    out: dict[str, Any] = {}
    out["positions"] = [float(v) for v in p.positions(state[0], state[1])]
    out["energies"] = [float(e) for e in p.energies(*state)]
    out["separate_frequencies"] = list(p.separate_frequencies())
    for a in dp.Angles:
        m, n = dp.matrices(p, a), dp.newton(p, a)
        out[f"matrices {a.name}"] = {"M": m.M, "K": m.K}
        out[f"newton {a.name}"] = {"M": n.M, "K": n.K}
        out[f"damping {a.name}"] = dp.damping(p, a)
        out[f"modes {a.name}"] = [
            {"frequency": md.frequency, "shape": md.shape, "ratio": md.ratio} for md in dp.modes(p, a)
        ]
    out["accelerations"] = list(dp.accelerations(p, *state))
    out["step_size"] = dp.step_size(p)
    out["rk4"] = dp.rk4(p, np.array(state), dp.step_size(p), 300)[::EVERY]
    out["linear_system"] = dp.linear_system(p)
    momenta = dp.momenta(p, *state)
    out["momenta"] = momenta
    out["speeds"] = list(dp.speeds(p, state[0], state[1], momenta * 1.5))
    return {"inputs": {"pendulum": p, "state": state}, "outputs": out}


def _cut(values: np.ndarray, scale: float) -> np.ndarray:
    """`values` with what is round-off beside `scale` (under 1e-9 of it) set to zero, as machines differ there."""
    return np.where(np.abs(values) < 1e-9 * scale, 0.0, values)


def _books_closed(ev) -> dict | None:
    """An energy view less its residual, which is round-off and differs by machine: its rows, and its text up to
    where it says what the books close to."""
    if ev is None:
        return None
    out = plain(ev)
    del out["residual"]
    out["text"] = out["text"].split(" It closes")[0]
    return out


def _live_disc(p, script: list) -> dict:
    """A live disc on its block run by `script`: frames of 1/60 s (a number: how many), ("set", system),
    ("hold", x, s), ("let_go",), ("reset",). Its record, books and energy balance at the end."""
    from vib_tutorial.view_models import live_disc_block as ldb

    live = ldb.LiveDiscBlock(p)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "set":
            live.set_system(step[1])
        elif step[0] == "hold":
            live.hold(step[1], step[2])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "reset":
            live.reset()
    n = live.record.size
    ev = ldb.energy_view(live.record.t[:n], live.record.y[:n])
    books = {
        "t": live.t,
        "z": live.z,
        "held": live.held,
        "changed_at": live.changed_at,
        "edits": live.edits,
        "books": live.books,
        "stuck": live.stuck,
        "floor_force": live.floor_force,
        "angle": live.angle,
        "accelerations": list(live.accelerations()),
        "contact": live.contact(),
        "stored": live.stored(),
    }
    return {
        "inputs": {"system": p, "script": script},
        "outputs": {"record": record(live), "books": books, "energy": _books_closed(ev)},
    }


def _live_double_pendulum(p, script: list) -> dict:
    """A live double pendulum run by `script`: frames of 1/60 s (a number), ("set", pendulum), ("hold", θ₁, θ₂),
    ("let_go",), ("reset",). Its record, books and energy balance at the end."""
    from vib_tutorial.view_models import live_double_pendulum as ldp

    live = ldp.LiveDoublePendulum(p)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "set":
            live.set_pendulum(step[1])
        elif step[0] == "hold":
            live.hold(step[1], step[2])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "reset":
            live.reset()
    n = live.record.size
    ev = ldp.energy_view(live.record.t[:n], live.record.y[:n])
    books = {
        name: getattr(live, name)
        for name in "t z ghost twin held changed_at edits dissipated released changes stored".split()
    }
    books["apart"] = live.apart()
    return {
        "inputs": {"pendulum": p, "script": script},
        "outputs": {"record": record(live), "books": books, "energy": _books_closed(ev)},
    }


def _live_deriving_scripts() -> tuple[dict, dict]:
    from vib_tutorial.core.disc_block import DiscBlock, Shape
    from vib_tutorial.core.double_pendulum import DoublePendulum

    disc, pend = DiscBlock(), DoublePendulum()
    discs = {
        "plucked, rings down and sticks": (disc, [("hold", 0.03, -0.02), 3, ("let_go",), 240]),
        "a ring, then a heavier block mid-run, then a lighter disc": (
            disc,
            [
                ("hold", 0.02, 0.03),
                ("let_go",),
                40,
                ("set", replace(disc, shape=Shape.RING)),
                30,
                ("set", replace(disc, shape=Shape.RING, block=4.0)),
                30,
                ("set", replace(disc, shape=Shape.RING, block=4.0, disc=0.5)),
                40,
            ],
        ),
        "no friction, a stiffer wall spring, reset, plucked again": (
            replace(disc, friction=0.0),
            [
                ("hold", 0.0, 0.04),
                ("let_go",),
                50,
                ("set", replace(disc, friction=0.0, k1=900.0)),
                40,
                ("reset",),
                ("hold", 0.01, 0.0),
                ("let_go",),
                30,
            ],
        ),
        "held mid-run, changed while held, let go": (
            disc,
            [
                ("hold", 0.02, 0.0),
                ("let_go",),
                30,
                ("hold", -0.01, 0.02),
                ("set", replace(disc, k2=400.0)),
                5,
                ("let_go",),
                60,
            ],
        ),
    }
    pendulums = {
        "a small swing beside its ghost": (pend, [("hold", 0.1, 0.15), 2, ("let_go",), 180]),
        "a large swing: the twin parts": (pend, [("hold", 2.0, 2.6), ("let_go",), 300]),
        "damped joints, a heavier lower bob mid-swing, a longer rod": (
            replace(pend, pivot_damping=0.05, elbow_damping=0.02),
            [
                ("hold", 0.6, -0.4),
                ("let_go",),
                60,
                ("set", replace(pend, pivot_damping=0.05, elbow_damping=0.02, lower=2.0)),
                60,
                ("set", replace(pend, pivot_damping=0.05, elbow_damping=0.02, lower=2.0, lower_length=0.8)),
                60,
            ],
        ),
        "reset, then held over the top": (
            pend,
            [("hold", 0.3, 0.0), ("let_go",), 30, ("reset",), ("hold", 3.0, 3.0), ("let_go",), 120],
        ),
    }
    return discs, pendulums


def deriving() -> dict:
    """Deriving the equations' core (`core/disc_block.py`, `core/double_pendulum.py`) and live models
    (`view_models/live_disc_block.py`, `live_double_pendulum.py`): each system's matrices in both coordinates, modes,
    accelerations, contact and pull, the disc's exact steps through stick and slip, the pendulum's RK4 steps, momenta
    and speeds; and live runs scripted through plucks, live changes, holds and resets."""
    cases: dict[str, Any] = {}
    for name, p in _disc_blocks().items():
        cases[f"disc: {name}"] = _disc_case(p)
    for name, p in _double_pendulums().items():
        cases[f"pendulum: {name}"] = _double_pendulum_case(p)
    discs, pendulums = _live_deriving_scripts()
    for name, (p, script) in discs.items():
        cases[f"live disc: {name}"] = _live_disc(p, script)
    for name, (p, script) in pendulums.items():
        cases[f"live pendulum: {name}"] = _live_double_pendulum(p, script)
    return {
        "about": "Deriving the equations' core and live models, for native/models' disc_block, double_pendulum, "
        "live_disc_block and live_double_pendulum.",
        "cases": plain(cases),
    }


def _deriving_state(setup: dict):
    from vib_tutorial.view_models.deriving import DerivingTrial

    return DerivingTrial("", "", **setup)


def _thinned(curve) -> dict:
    """A curve's length and every `EVERY`th point."""
    return {"n": int(curve.x.size), "x": plain(curve.x[::EVERY]), "y": plain(curve.y[::EVERY])}


def deriving_views() -> dict:
    """Deriving the equations' views (`view_models/deriving.py`): for each state (the opening one, each trial's, the
    other coordinates and angles, a slider, damped joints), the numbers under the boxes, the Equations and Two ways
    tabs' derivations in both coordinates; each body's free-body diagram at made-up states (moving, sliding, stuck,
    held), unscaled and on scales through time; and the Two ways tab's constraint forces from live runs as the page
    makes them (a trial's pull let go, then frames), thinned."""
    from vib_tutorial.core.disc_block import Coordinates, Shape
    from vib_tutorial.core.double_pendulum import Angles
    from vib_tutorial.course import deriving_trials as dt
    from vib_tutorial.view_models import deriving as view
    from vib_tutorial.view_models import live_disc_block as ldb
    from vib_tutorial.view_models import live_double_pendulum as ldp
    from vib_tutorial.view_models.free_body import ArrowScale

    states = {
        "opening": view.DerivingTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in dt.TRIALS},
        "a slider, absolute coordinates": view.DerivingTrial(
            "", "", shape=Shape.SLIDER, coordinates=Coordinates.ABSOLUTE, k1=900.0
        ),
        "damped joints, relative angles": view.DerivingTrial(
            "", "", system=view.PENDULUM, damping=0.05, angles=Angles.RELATIVE, lower=2.0, lower_length=0.8
        ),
    }
    discs = [  # (z, floor, stuck, held)
        ([0.02, 0.005, 0.0, 0.0], 0.0, False, False),
        ([0.01, -0.02, 0.1, -0.3], 0.3, False, False),
        ([0.01, -0.02, 0.0, -0.3], -0.2, True, False),
        ([0.01, -0.02, 0.0, 0.0], 0.0, False, True),
    ]
    bobs = [([0.2, 0.3, 0.0, 0.0], False), ([2.0, 2.6, 1.5, -2.0], False), ([0.5, 0.8, 1.0, 1.0], True)]
    cases: dict[str, Any] = {}
    for name, state in states.items():
        d, pd = view.disc_block(state), view.double_pendulum(state)
        out: dict[str, Any] = {
            "disc_info": view.disc_info(d),
            "pendulum_info": view.pendulum_info(pd),
            "disc_equations": [view.disc_equations(d, c) for c in Coordinates],
            "disc_two_ways": view.disc_two_ways(d),
            "pendulum_equations": [view.pendulum_equations(pd, a) for a in Angles],
            "pendulum_two_ways": view.pendulum_two_ways(pd),
            "block_bodies": [view.block_body(d, np.array(z), f, st, h) for z, f, st, h in discs],
            "disc_bodies": [view.disc_body(d, np.array(z), f, st, h) for z, f, st, h in discs],
            "bob_bodies": [list(view.bob_bodies(pd, np.array(z), h)) for z, h in bobs],
        }
        scales = [ArrowScale(1.0) for _ in range(5)]
        scaled = []
        for i, (z, f, st, h) in enumerate(discs * 2):
            t = 0.7 * i
            scaled.append(
                [
                    view.block_body(d, np.array(z) * (1 + 0.37 * i), f, st, h, scales[0], t),
                    view.disc_body(d, np.array(z) * (1 + 0.37 * i), f, st, h, scales[1], scales[2], t),
                    *view.bob_bodies(pd, np.array(bobs[i % 3][0]), bobs[i % 3][1], (scales[3], scales[4]), t),
                ]
            )
        out["scaled"] = scaled
        cases[name] = {"inputs": {"state": plain(state)}, "outputs": plain(out)}

    for t in dt.TRIALS:
        state = replace(t, predict=None)
        disc = state.system == view.DISC
        live: Any = (
            ldb.LiveDiscBlock(view.disc_block(state)) if disc else ldp.LiveDoublePendulum(view.double_pendulum(state))
        )
        checkpoints = []
        empty_t, empty_y = live.record.window(view.CONSTRAINT_SECONDS)
        first = (
            view.contact_view(live.system, empty_t, empty_y)
            if disc
            else view.pulls_view(live.pendulum, empty_t, empty_y)
        )
        if disc:
            live.hold(state.pull1 / 1000, state.pull2 / 1000)
        else:
            live.hold(math.radians(state.pull1), math.radians(state.pull2))
        live.let_go()
        for frames in (30, 300, 420):
            for _ in range(frames):
                live.advance(1 / 60)
            tw, yw = live.record.window(view.CONSTRAINT_SECONDS)
            v = view.contact_view(live.system, tw, yw) if disc else view.pulls_view(live.pendulum, tw, yw)
            checkpoints.append(
                {
                    "t": live.t,
                    "n": int(tw.size),
                    "curves": [_thinned(c) for c in v.curves],
                    "names": list(v.names),
                    "note": v.note,
                }
            )
        cases[f"live: {t.name}"] = {
            "inputs": {"state": plain(state), "frames": [30, 300, 420]},
            "outputs": {
                "empty": {"names": list(first.names), "note": first.note, "curves": len(first.curves)},
                "checkpoints": plain(checkpoints),
            },
        }
    return {"about": "Deriving the equations' views, for native/models' deriving_views.", "cases": cases}


def deriving_problems() -> dict:
    """Deriving the equations' practice problems (`course/deriving_trials.PROBLEMS`)."""
    from vib_tutorial.course.deriving_trials import PROBLEMS

    return {
        "about": "Deriving the equations' practice problems (course/deriving_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, _deriving_state),
    }


# ------------------------------------------------------------------ Coordinates & bases


def _two_masses() -> dict:
    """Two masses: the page's, a damped one, unequal masses and walls, and no coupling spring."""
    from vib_tutorial.core.bases import TwoMass

    return {
        "the page's": TwoMass(),
        "damped": TwoMass(c=0.8),
        "unequal": TwoMass(m1=1.5, m2=0.6, k1=300.0, k2=150.0, k3=500.0, c=0.3),
        "uncoupled": TwoMass(k2=0.0, k3=250.0),
    }


def _bases_case(p) -> dict:
    from vib_tutorial.core import bases

    M, C, K = p.matrices()
    hz, shapes = p.modes()
    arrows = {
        "the masses": np.eye(2),
        "skewed": np.column_stack([bases.direction(20.0), bases.direction(115.0)]),
        "the modes": shapes,
    }
    rails = [0.0, 30.0, 45.0, 100.0, 135.0]
    out: dict[str, Any] = {
        "M": M,
        "C": C,
        "K": K,
        "hz": hz,
        "shapes": shapes,
        "in bases": {
            name: {
                "M": bases.transformed(V, M),
                "C": bases.transformed(V, C),
                "K": bases.transformed(V, K),
                "hz": bases.frequencies(bases.transformed(V, M), bases.transformed(V, K)),
            }
            for name, V in arrows.items()
        },
        "rails": [
            {
                "degrees": d,
                "u": bases.direction(d),
                "rayleigh": bases.rayleigh(bases.direction(d), M, K),
                "hz": bases.rayleigh_hz(bases.direction(d), M, K),
                "angle": bases.angle(-bases.direction(d)),
                "unit": bases.unit(-3.0 * bases.direction(d)),
            }
            for d in rails
        ],
        "state matrix": bases.state_matrix(M, C, K),
    }
    steps = bases.Steps(M, C, K, np.array([0.02, -0.01, 0.0, 0.3]))
    runs = [steps.advance(d) for d in (0.1, 0.0123, 0.25)]
    out["steps"] = {
        "h": steps.step_size(),
        "runs": [{"t": t[::5], "z": z[::5], "lost": lost[::5], "n": len(t)} for t, z, lost in runs],
        "t": steps.t,
        "z": steps.z,
        "dissipated": steps.dissipated,
    }
    return {"inputs": {"system": p}, "outputs": out}


def _live_bases(p, script: list) -> dict:
    """Live two masses run by `script`: frames of 1/60 s (a number: how many), ("set", system), ("rail", degrees or
    None), ("hold", x₁, x₂), ("hold_state", x₁, x₂, v₁, v₂), ("let_go",), ("reset",). Its record, books, the rail's
    measured frequency and energy balance at the end."""
    from vib_tutorial.core.bases import direction
    from vib_tutorial.view_models import live_bases as lb

    live = lb.LiveBases(p)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "set":
            live.set_system(step[1])
        elif step[0] == "rail":
            live.set_rail(None if step[1] is None else direction(step[1]))
        elif step[0] == "hold":
            live.hold(np.array(step[1:3]))
        elif step[0] == "hold_state":
            live.hold_state(np.array(step[1:3]), np.array(step[3:5]))
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "reset":
            live.reset()
    n = live.record.size
    ev = lb.energy_view(live.record.t[:n], live.record.y[:n])
    books = {
        "t": live.t,
        "x": live.x,
        "v": live.v,
        "rail": live.rail,
        "held": live.held,
        "changed_at": live.changed_at,
        "edits": live.edits,
        "books": live.books,
        "stored": live.stored(),
        "rail_hz": live.rail_hz(),
    }
    return {
        "inputs": {"system": p, "script": script},
        "outputs": {"record": record(live), "books": books, "energy": _books_closed(ev)},
    }


def _live_bases_scripts() -> dict:
    from vib_tutorial.core.bases import TwoMass

    p, damped = TwoMass(), TwoMass(c=0.5)
    return {
        "plucked, on a rail, turned, taken off": (
            p,
            [("hold", 0.03, 0.01), ("let_go",), 40, ("rail", 30.0), 90, ("rail", 140.0), 60, ("rail", None), 40],
        ),
        "on a rail from rest, plucked, its frequency measured": (
            p,
            [("rail", 60.0), ("hold", 0.02, 0.03), ("let_go",), 150],
        ),
        "damped: heavier, lighter, a stiffer coupling spring": (
            damped,
            [
                ("hold", 0.02, -0.02),
                ("let_go",),
                30,
                ("set", replace(damped, m2=2.0)),
                30,
                ("set", replace(damped, m2=2.0, m1=0.5)),
                30,
                ("set", replace(damped, m2=2.0, m1=0.5, k2=300.0)),
                40,
            ],
        ),
        "a heavier mass on a rail, held on it and turned, reset": (
            damped,
            [
                ("rail", 45.0),
                ("hold", 0.03, 0.0),
                ("let_go",),
                40,
                ("set", replace(damped, m1=2.5)),
                30,
                ("hold", 0.0, 0.02),
                ("rail", 120.0),
                ("let_go",),
                40,
                ("reset",),
                ("hold", 0.01, 0.01),
                ("let_go",),
                30,
            ],
        ),
        "a state held whole, let go moving": (
            p,
            [("hold_state", 0.01, -0.02, 0.4, 0.1), 3, ("let_go",), 60],
        ),
    }


def bases() -> dict:
    """Coordinates & bases' core (`core/bases.py`) and live model (`view_models/live_bases.py`): each system's
    matrices, modes, the matrices and frequencies in three bases, Rayleigh along five rails, the state matrix and the
    exact steps; and live runs scripted through plucks, rails put on, turned and taken off, live changes, holds and
    resets."""
    cases: dict[str, Any] = {}
    for name, p in _two_masses().items():
        cases[f"system: {name}"] = _bases_case(p)
    for name, (p, script) in _live_bases_scripts().items():
        cases[f"live: {name}"] = _live_bases(p, script)
    return {
        "about": "Coordinates & bases' core and live model, for native/models' bases and live_bases.",
        "cases": plain(cases),
    }


def _re_im(z) -> list:
    """A complex array as [re, im] pairs, nested as it is."""
    a = np.asarray(z, dtype=complex)
    return np.stack([a.real, a.imag], axis=-1).tolist()


def _state_case(p) -> dict:
    """One system through `core/state_modes.py`: A's modes, the four bases and A in each, their coupling and what
    each pair passes, the complex columns, coordinates, and guessed shapes with the λ they ask for."""
    from vib_tutorial.core import state_modes as sm
    from vib_tutorial.core.bases import state_matrix

    M, C, K = p.matrices()
    A = state_matrix(M, C, K)
    modes = sm.state_modes(M, C, K)
    out: dict[str, Any] = {
        "system": [p.m1, p.m2, p.k1, p.k2, p.k3, p.c],
        "modes": [
            {
                "eigenvalues": _re_im(m.eigenvalues),
                "shape": _re_im(m.shape),
                "columns": m.columns,
                "swings": m.swings,
                # beside their mode's size, what's round-off about zero is cut: machines differ there
                "sigma": float(_cut(np.array([m.sigma]), m.natural)[0]),
                "omega": float(_cut(np.array([m.omega]), m.natural)[0]),
                "natural": m.natural,
                "zeta": float(_cut(np.array([m.zeta]), 1.0)[0]),
                "phase": float(_cut(np.array([m.phase]), 180.0)[0]),
                "ratio": _re_im(sm.ratio(m)),
            }
            for m in modes
        ],
        "own_frequency": [sm.own_frequency(M, K, i) for i in range(2)],
        "undamped_modes": list(sm.undamped_modes(M, K)),
    }
    ratios = (0.8 + 0.3j, -1.2 - 0.1j)
    bases = {name: sm.basis(name, M, C, K) for name in sm.BASES}
    bases["shape"] = sm.shape_basis(M, C, K, ratios)
    out["bases"] = {}
    for name, B in bases.items():
        Ab = sm.in_basis(B, A)
        out["bases"][name] = {
            "B": B,
            "in_basis": Ab,
            "coupling": float(_cut(np.array([sm.coupling(Ab)]), 1.0)[0]),
            "passed": [float(_cut(np.array([sm.passed(Ab, r)]), 1.0)[0]) for r in range(2)],
            "coordinates": sm.coordinates(B, np.array([[0.03, -0.01, 0.2, 0.5], [0.0, 0.02, -0.4, 0.1]])),
        }
    Y = sm.complex_columns(bases["state"], [m.swings for m in modes])
    out["complex_columns"] = _re_im(Y)
    out["guessed"] = []
    for r in (*ratios, 1.0 + 0j, -1.0 + 0j, 0.0 + 2.0j):
        psi, lam = sm.guessed_mode(M, C, K, r)
        out["guessed"].append(
            {"ratio": _re_im(r), "shape": _re_im(psi), "lambda": _re_im(lam), "pair": sm.pair_columns(psi, lam)}
        )
    return out


def state_modes() -> dict:
    """State-space modes' core (`core/state_modes.py`): for each system (the bases page's, damped equal masses,
    damped unequal masses, one mode overdamped, both overdamped, no coupling spring), A's modes, the four bases and A
    in each, the coupling and what each pair passes, the complex columns, coordinates, and guessed shapes."""
    from vib_tutorial.core.bases import TwoMass

    systems = {
        "undamped": TwoMass(),
        "damped equal masses": TwoMass(c=2.0),
        "damped unequal masses": TwoMass(m2=2.0, c=3.0),
        "one mode overdamped": TwoMass(m2=2.0, c=25.0),
        "both overdamped": TwoMass(c=80.0),
        "no coupling spring, damped": TwoMass(m2=1.5, k2=0.0, c=1.0),
        "light and stiff": TwoMass(m1=0.2, m2=3.0, k1=900.0, k2=250.0, k3=60.0, c=4.0),
    }
    return {
        "about": "State-space modes' core, for native/models' state_modes.",
        "cases": plain({name: _state_case(p) for name, p in systems.items()}),
    }


def _bases_state(setup: dict):
    from vib_tutorial.view_models.bases import BasesTrial

    return BasesTrial("", "", **setup)


def bases_views() -> dict:
    """Coordinates & bases' views (`view_models/bases.py`): for each state (the opening one, each trial's, one arrow
    damped, arrows along one line, damped unequal masses on the modes, a heavy weighted mass), the plane's still parts,
    the matrices, the readouts, the weights and the modes' angle, arrows dragged and snapped, the parallelogram; and
    from a live run plucked as the page plucks it, the coordinates, the energy along each arrow, its bars and
    triangles, thinned, and the One arrow tab with rails landed."""
    from vib_tutorial.course import bases_trials as bt
    from vib_tutorial.view_models import bases as view
    from vib_tutorial.view_models import live_bases as lb

    states = {
        "opening": view.BasesTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in bt.TRIALS},
        "one arrow at 30°, damped": view.BasesTrial(
            "", "", c=0.6, rail=True, v1=(0.866025, 0.5), pluck=(0.03, 0.02), theory=True
        ),
        "arrows along one line": view.BasesTrial("", "", v1=(1.0, 0.5), v2=(2.0, 1.0004), pluck=(0.02, 0.01)),
        "damped unequal masses on the modes": view.BasesTrial(
            "", "", m2=2.0, c=0.5, v1=bt._modes(bt.UNEQUAL)[0], v2=bt._modes(bt.UNEQUAL)[1], pluck=(0.04, 0.0)
        ),
        "a heavy mass, weighted": view.BasesTrial("", "", m2=10.0, k2=250.0, weighted=True, modes=True),
    }
    tips = [(0.03, 0.031), (-0.01, 0.0405), (0.0, 0.0), (0.2, -0.001), (0.004, 0.0002), (-0.05, -0.049)]
    cases: dict[str, Any] = {}
    for name, state in states.items():
        s, V = view.system(state), view.basis(state)
        w = view.weights(s, state.weighted)
        rail_u = V[:, 0] / float(np.hypot(*V[:, 0]))
        out: dict[str, Any] = {
            "plane": view.plane_view(s, V, state.rail, state.modes, state.weighted),
            "matrices": view.matrices_view(s, V, state.rail),
            "weights": w,
            "mode_angle": [view.mode_angle(s, False), view.mode_angle(s, True)],
            "snap_targets": list(view.snap_targets(s)),
            "dragged": [view.arrow_dragged(t, view.snap_targets(s)) for t in tips],
            "dragged free": [view.arrow_dragged(t) for t in tips],
            "unweighted": view.unweighted(w, (0.01, -0.02)),
            "projection": [
                view.projection(V, state.rail, np.array(x), wt)
                for x in ((0.02, 0.01), (-0.013, 0.027))
                for wt in (None, w)
            ],
            "readouts": [
                view.readout(np.array([0.0123, -0.0045]), V, held=True, plucked=False, rail=None, hz=None),
                view.readout(np.zeros(2), V, held=False, plucked=False, rail=None, hz=None),
                view.readout(np.array([0.0123, -0.0045]), V, held=False, plucked=True, rail=None, hz=None),
                view.readout(np.array([0.0123, 0.0071]), V, held=False, plucked=True, rail=rail_u, hz=None),
                view.readout(np.array([0.0123, 0.0071]), V, held=False, plucked=True, rail=rail_u, hz=3.4567),
            ],
        }
        live = lb.LiveBases(s)
        if state.rail:
            live.set_rail(V[:, 0])
        live.hold(np.array(state.pluck if any(state.pluck) else (0.03, -0.01)))
        live.let_go()
        for _ in range(90):
            live.advance(1 / 60)
        n = live.record.size
        y = live.record.y[:n]
        x, v = y[:, 0:2], y[:, 2:4]
        sh = view.shares(s, V, state.rail, x, v)
        q = view.coordinates(V, state.rail, x)
        out["live"] = {
            "n": n,
            "q": q[::EVERY],
            "own": [e[::EVERY] for e in sh.own],
            # along the modes the cross term is round-off about zero, which differs by machine: cut to zero
            "coupling": _cut(sh.coupling, max(np.abs(e).max() for e in sh.own))[::EVERY],
            "note": sh.note,
            "sum": view.energy_sum(sh),
            "triangles": [
                replace(t, cross=float(_cut(np.array([t.cross]), t.span**2)[0]))
                for t in view.energy_triangles(s, V, state.rail, x, v)
            ],
            "rail_hz": live.rail_hz(),
        }
        rec = view.RailRecorder()
        k = view.key(s)
        other = view.key(replace(s, k2=s.k2 + 50.0))
        landed = [
            rec.update(a, view.rayleigh_hz(view.direction(a), *s.matrices()[::2]), k, i)
            for i, a in enumerate((0.0, 30.0, 30.3, 45.0, 100.0))
        ]
        landed.append(rec.update(30.3, view.rayleigh_hz(view.direction(30.3), *s.matrices()[::2]), k, 9.0))
        landed.append(rec.update(60.0, 4.5, other, 10.0))
        out["rails"] = {
            "landed": landed,
            "points": [(p.angle, p.hz, p.t) for p in rec.points],
            "views": [
                view.rail_view(s, rec.current(k)[:n_], rec.earlier(k), theory, now)
                for n_, theory, now in (
                    (0, False, None),
                    (1, False, 30.0),
                    (2, True, None),
                    (4, False, 45.0),
                    (4, True, 100.0),
                )
            ],
        }
        cases[name] = {"inputs": {"state": plain(state)}, "outputs": plain(out)}
    return {"about": "Coordinates & bases' views, for native/models' bases_trials and bases_views.", "cases": cases}


def bases_problems() -> dict:
    """Coordinates & bases' practice problems (`course/bases_trials.PROBLEMS`)."""
    from vib_tutorial.course.bases_trials import PROBLEMS

    return {
        "about": "Coordinates & bases' practice problems (course/bases_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, _bases_state),
    }


def _state_space_state(setup: dict):
    from vib_tutorial.view_models.state_space import StateTrial

    return StateTrial("", "", **setup)


def _x_plane_cut(xp):
    """The (x₁, x₂) plane with Im ψ's round-off about zero (a real shape's, alone in its array) cut beside the shape's
    drawn size: machines differ there."""
    from vib_tutorial.view_models.state_space import ARROW, MM

    size = ARROW * MM
    return replace(xp, shapes=tuple(replace(m, im=tuple(_cut(np.array(m.im), size).tolist())) for m in xp.shapes))


def state_space_views() -> dict:
    """State-space modes' views (`view_models/state_space.py`): for each state (the opening one, each trial's, both
    modes overdamped, your own shapes set, no coupling spring), every basis's labels, names and pairs as shapes, the
    matrices written real and complex, the (x₁, x₂) plane, the starts and where they put the planes' pairs, the
    Sizes tab's sizes and note, a state placed on a plane, and drags snapped."""
    from vib_tutorial.course import state_space_trials as st
    from vib_tutorial.view_models import state_space as view

    states = {
        "opening": view.StateTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in st.TRIALS},
        "both overdamped": view.StateTrial("", "", m2=1.0, c=80.0, basis=view.STATE),
        "your own shapes": view.StateTrial("", "", c=3.0, basis=view.OWN, own1=(0.9, 0.2), own2=(-0.6, 0.1)),
        "no coupling spring": view.StateTrial("", "", k2=0.0, c=2.0, basis=view.MASS),
    }
    cases: dict[str, Any] = {}
    for name, t in states.items():
        s = view.system(t)
        own = view.own_of(t)
        x = np.array([[0.03, -0.01], [0.0, 0.02], [-0.012, 0.004]])
        v = np.array([[0.2, 0.5], [-0.4, 0.1], [0.0, -0.3]])
        out: dict[str, Any] = {
            "state": plain(t),
            "undamped_ratios": _re_im(view.undamped_ratios(s)),
            "own_span": [view.own_span(s, r) for r in range(2)],
            "x_plane": _x_plane_cut(view.x_plane(s)),
            "sizes": view.sizes(s, x, v),
            "starts": [
                {
                    "state": list(view.start_state(s, i)),
                    "conditions": view.start_conditions(s, i),
                    "note": view.start_note(s, i, t.basis, own),
                }
                for i in range(len(view.STARTS))
            ],
            "snapped": [
                _re_im(view.snap(s, r, at))
                for r in range(2)
                for at in (complex(0.2, 0.1), view.ratio(view.modes(s)[r]) + complex(0.01, -0.01), complex(9.0, -9.0))
            ],
            "bases": {},
        }
        for which in range(4):
            if which == view.OWN and not np.isfinite(view.own_span(s, 0) + view.own_span(s, 1)):
                continue  # a mode of M and K that's one mass alone has no ratio: your own shapes are NaN there
            B = view.basis_of(s, which, own)
            w = view.pairs(B, x, v)
            out["bases"][view.BASIS_NAMES[which]] = {
                "B": B,
                "labels": list(view.labels(s, which)),
                "names": list(view.names(s, which)),
                "complex_names": list(view.complex_names(s, which)),
                "pairs_swing": list(view.pairs_swing(s, which)),
                "pairs": w,
                "placed": list(view.place(B, w[0], 1, 3.0, -2.0)),
                "matrices": [
                    view.matrices_view(s, which, own, 1 if which == view.OWN else None, wr) for wr in range(2)
                ],
                "shapes": [list(view.pair_shapes(s, which, own, wr)) for wr in range(2)],
            }
        cases[name] = out
    return {
        "about": "State-space modes' views, for native/models' state_space_views.",
        "cases": plain(cases),
    }


def state_space_problems() -> dict:
    """State-space modes' practice problems (`course/state_space_trials.PROBLEMS`)."""
    from vib_tutorial.course.state_space_trials import PROBLEMS

    return {
        "about": "State-space modes' practice problems (course/state_space_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, _state_space_state),
    }


def rigid_body() -> dict:
    """3D rigid body's core (`core/rotation.py`, `core/rigid_body.py`, `view_models/live_rigid_body.py`): the
    rotations written every way (matrices, Euler's angles and their rates, quaternions and their axes and angles,
    products, transforms, projections); five bodies' tensors, principal axes (where the moments differ: a repeated
    moment's axes are any in its plane) and corners; frames turned and snapped; the transport theorem at samples
    of a run in fixed and body axes; a tumbler stepped free, thinned, kicked and changed; the three ways of stepping
    compared; and a live run started, changed and kicked, its record and books."""
    from vib_tutorial.core import rotation as rot
    from vib_tutorial.core.rigid_body import (
        Body,
        Shape,
        Torque,
        Tumbler,
        compare,
        in_frame,
        products_share,
        snapped,
    )
    from vib_tutorial.view_models import live_rigid_body as lrb

    out: dict[str, Any] = {}
    quaternions = [
        [1.0, 0.0, 0.0, 0.0],
        list(np.array([0.9, 0.1, -0.3, 0.2]) / np.linalg.norm([0.9, 0.1, -0.3, 0.2])),
        list(np.array([0.05, 0.99, 0.1, -0.05]) / np.linalg.norm([0.05, 0.99, 0.1, -0.05])),
        list(np.array([0.02, 0.1, 0.98, 0.15]) / np.linalg.norm([0.02, 0.1, 0.98, 0.15])),
        list(np.array([-0.1, 0.05, -0.2, 0.97]) / np.linalg.norm([-0.1, 0.05, -0.2, 0.97])),
    ]
    out["quaternions"] = [
        {
            "q": q,
            "matrix": rot.matrix(np.array(q)),
            "back": rot.quaternion(rot.matrix(np.array(q))),
            "axis_angle": list(rot.axis_angle(np.array(q))),
            "times_next": rot.multiply(np.array(q), np.array(quaternions[(i + 1) % len(quaternions)])),
        }
        for i, q in enumerate(quaternions)
    ]
    angles = [(0.3, 0.8, -1.2), (2.5, 2.9, 0.4), (-1.0, 0.0, 0.7), (0.6, math.pi, -0.2), (1.1, 1e-9, 0.5)]
    out["euler"] = [
        {"angles": a, "matrix": rot.from_euler(*a), "back": list(rot.to_euler(rot.from_euler(*a)))} for a in angles
    ]
    out["about"] = [rot.about(axis, 0.7) for axis in range(3)]
    rates = [(0.8, 0.3, (1.0, -2.0, 5.0)), (1e-8, 0.3, (1.0, -2.0, 5.0)), (1e-8, 0.0, (0.0, 0.0, 2.0))]
    out["euler_rates"] = [
        {"theta": th, "psi": ps, "w": w, "rates": list(rot.euler_rates(th, ps, np.array(w)))} for th, ps, w in rates
    ]
    out["homogeneous"] = rot.homogeneous(rot.matrix(np.array(quaternions[1])), np.array([0.1, -0.2, 0.3]))
    points = np.array([[0.1, 0.2, 0.3], [-0.4, 0.05, 0.2]])
    out["projections"] = {
        "z_up": [list(rot.project_z_up(p, 0.6, 0.4)) for p in points],
        "y_up": [list(rot.project_y_up(p, 0.6, 0.4)) for p in points],
    }

    bodies = {
        "box": Body(),
        "cylinder": Body(Shape.CYLINDER, 2.0, 0.1, 0.0, 0.4),
        "sphere": Body(Shape.SPHERE, 3.0, 0.15),
        "box with a point mass": Body(point=0.4, offset=(0.1, -0.05, 0.08)),
        "cylinder with a point mass": Body(Shape.CYLINDER, 2.0, 0.1, 0.0, 0.4, point=0.3, offset=(0.05, 0.02, 0.15)),
    }

    def body_case(b: Body) -> dict:
        moments, P = b.principal()
        distinct = bool(np.min(np.diff(moments)) > 1e-9 * moments[-1])
        return {
            "body": {
                "shape": b.shape.name,
                "mass": b.mass,
                "a": b.a,
                "b": b.b,
                "c": b.c,
                "point": b.point,
                "offset": list(b.offset),
            },
            "total": b.total,
            "shape_inertia": b.shape_inertia(),
            "centre": b.centre(),
            "inertia": b.inertia(),
            "moments": moments,
            "axes": P if distinct else None,
            "corners": b.corners(),
        }

    out["bodies"] = {name: body_case(b) for name, b in bodies.items()}
    lumpy = bodies["box with a point mass"]
    I = lumpy.inertia()
    _, P = lumpy.principal()
    near = P @ rot.about(2, math.radians(3.0))
    far = rot.from_euler(0.3, 0.5, 0.2)
    out["frames"] = {
        "in_frame": in_frame(I, far),
        "share": [products_share(I), products_share(in_frame(I, P)), products_share(in_frame(I, far))],
        "snapped near": snapped(near, P, 5.0),
        "snapped far": snapped(far, P, 5.0),
        "snapped swapped": snapped(near[:, [1, 0, 2]] * np.array([1.0, 1.0, -1.0]), P, 5.0),
    }

    # the transport theorem at samples of a run, in fixed axes and the body's
    sim = Tumbler(lumpy, (1.0, 5.0, 0.5))
    s = sim.advance(0.2)
    rows = np.transpose(rot.matrix(s.q), (0, 2, 1))
    fixed = np.broadcast_to(np.eye(3), rows.shape)

    def snap(axes: np.ndarray, turning: rot.Turning, k: int) -> dict:
        sn = rot.snapshot(s.t, rows, axes, s.momentum, s.torque, I, turning, k)
        return {
            "t": sn.t,
            "orientation": sn.orientation,
            "frame": sn.frame,
            "inertia": sn.inertia,
            "omega": sn.omega,
            "momentum": sn.momentum,
            "rate": sn.rate,
            "frame_rate": sn.frame_rate,
            "torque": sn.torque,
            "turn": sn.turn,
            "carried": sn.carried,
        }

    n = len(s.t)
    out["snapshot"] = {
        "run": {"body": "box with a point mass", "omega": [1.0, 5.0, 0.5], "duration": 0.2},
        "cases": [
            {"turning": turning.name, "k": k, "snapshot": snap(axes, turning, k)}
            for turning, axes in ((rot.Turning.FIXED, fixed), (rot.Turning.BODY, rows))
            for k in (0, 1, n // 2, n - 1)
        ],
    }

    # a tumbler: free, thinned, short of steps, kicked, changed
    def tumbler_state(tb: Tumbler) -> dict:
        return {
            "t": tb.t,
            "q": list(tb.q),
            "L": list(tb.L),
            "work": tb.work,
            "energy": tb.energy(),
            "last_steps": tb.last_steps,
            "dropped": tb.dropped,
        }

    def samples(sm) -> dict:
        return {"t": sm.t, "q": sm.q, "momentum": sm.momentum, "torque": sm.torque, "work": sm.work}

    omega = lrb.start_rate(lumpy, 1, 20.0, 2.0)
    free = Tumbler(lumpy, tuple(omega))
    step = free.step_size()
    stride = free.store_stride(step)
    all_steps = free.advance(0.5)
    thinned = free.advance(0.5, thin=True)
    short = free.advance(1.0, max_steps=50)
    free_state = tumbler_state(free)
    free.held = Torque.BODY
    free.torque = (0.2, 0.0, 0.1)
    free.kick(0.05)
    kicked = free.advance(0.3, thin=True)
    kicked_state = tumbler_state(free)
    jump = free.set_body(replace(lumpy, point=0.8))
    after = free.advance(0.2, thin=True)
    out["tumbler"] = {
        "omega": omega,
        "step": step,
        "stride": stride,
        "all steps": {"n": len(all_steps.t), "last": samples(all_steps)["q"][-1], "L": all_steps.momentum[-1]},
        "thinned": samples(thinned),
        "short": {"n": len(short.t)},
        "free": free_state,
        "kicked": samples(kicked),
        "kicked state": kicked_state,
        "jump": jump,
        "after": samples(after),
        "end": tumbler_state(free),
    }

    q0 = rot.quaternion(rot.from_euler(0.4, 0.9, -0.3))
    drift = compare(lumpy, np.array([0.5, 4.0, 0.3]), q0, 0.5, 0.02)
    locked = compare(lumpy, np.array([0.5, 4.0, 0.3]), np.array([1.0, 0.0, 0.0, 0.0]), 0.1, 0.02)
    out["compare"] = {"q0": q0, "drift": plain(drift), "locked": plain(locked)}

    live = lrb.LiveRigidBody(replace(lumpy, point=0.3, offset=(0.1, 0.0, 0.05)))
    live.start(1, 15.0, 3.0, (20.0, 30.0, 10.0))
    live.advance(0.5)
    live.set_body(replace(live.body, point=0.6))
    live.advance(0.3)
    live.kick((0.01, 0.0, 0.02), Torque.SPACE)
    live.advance(0.4)
    live.kick((0.0, 0.01, 0.0), Torque.BODY)
    live.advance(0.2)
    t, y = live.record.t[: live.record.size], live.record.y[: live.record.size]
    out["live"] = {
        "start_q": live.start_q,
        "t": t,
        "rows": y,
        "edits": live.edits,
        "omega": live.omega(),
        "energy": _books_closed(lrb.energy_view(t, y)),
    }
    return {
        "about": "3D rigid body's core, for native/models' rotation, rigid_body and live_rigid_body.",
        "cases": plain(out),
    }


def rigid_body_views() -> dict:
    """3D rigid body's views (`view_models/rigid_body.py`, `components.py`): for each state (the opening one, each
    trial's, a cylinder, a sphere), the info line, the Principal axes tab at the body's axes, a turned frame and the
    principal axes, a drag snapped and not, the nudge note, the orientation at the pose, and the Components tab's
    every show in every frame over a short run (its q, L and τ given); then the notes, the readout, a drift note,
    the kicks and the drags."""
    from vib_tutorial.core import rotation
    from vib_tutorial.core.rigid_body import Drift, Tumbler
    from vib_tutorial.course import rigid_body_trials as rt
    from vib_tutorial.view_models import components as cv
    from vib_tutorial.view_models import rigid_body as view

    states = {
        "opening": view.RigidTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in rt.TRIALS},
        "a cylinder": view.RigidTrial("", "", shape=view.Shape.CYLINDER, a=0.05, c=0.2, point=0.2, point_z=0.08),
        "a sphere": view.RigidTrial("", "", shape=view.Shape.SPHERE, a=0.1),
    }
    cases: dict[str, Any] = {}
    for name, t in states.items():
        body = view.body_of(t)
        moments, P = body.principal()
        scale = float(moments.max())
        tilted = view.turned(np.eye(3), np.array([1.0, 0.0, 0.0]), np.array([1.0, 0.3, 0.1]))
        frames = {"body": np.eye(3), "tilted": tilted, "principal": P}
        q0 = rotation.from_euler(*(math.radians(v) for v in view.pose(t)))
        tumbler = Tumbler(body, np.array([0.4, 2.0, 0.3]) * max(t.rate, 1.0), q0)
        run = tumbler.advance(0.6, thin=False)
        k = slice(0, len(run.t), max(1, len(run.t) // 12))
        q, L = run.q[k], run.momentum[k]
        tau = np.outer(np.linspace(0.0, 1.0, len(q)), [0.01, -0.02, 0.005])
        rows = view.body_rows(q)
        shows: dict[str, Any] = {}
        for show in range(len(cv.SHOWS)):
            for frame in view.FRAMES:
                got = view.components(body, show, frame, rows, L, tau)
                s = cv.series(show, view.AXIS_NAMES[frame], got)
                size = scale if show == cv.SHOW_I else float(np.abs(got).max()) or 1.0
                shows[f"{show} {frame.name}"] = {
                    "labels": list(s.labels),
                    "name": s.name,
                    "unit": s.unit,
                    "curves": [_cut(np.asarray(c), size) for _, c in s.curves],
                    "size": None if s.size is None else s.size,
                }
        o = view.orientation_view(0.3, q[-1], L[-1], body)
        out: dict[str, Any] = {
            "state": plain(t),
            "info": view.info(body),
            "axes": {},
            "snap": {
                which: _cut(view.frame_after_drag(np.eye(3), P, np.array([1.0, 0.0, 0.0]), to), 1.0)
                for which, to in (("near", P[:, 0] + 0.02 * P[:, 1]), ("far", np.array([1.0, 1.0, 0.0])))
            },
            "nudge": view.nudge_note(t),
            "run": {"q": q, "L": L, "tau": tau},
            "spin_body": view.spin_in_body(body, q, L),
            "spin_space": view.spin_in_space(body, q, L),
            "directions": view.directions(np.vstack([L, np.zeros((1, 3))])),
            "shows": shows,
            "orientation": {
                "B": o.B,
                "angles": list(o.angles),
                "locked": o.locked,
                "rates": list(o.rates),
                "sin_theta": o.sin_theta,
                "q": o.q,
                "chi": o.chi,
                "axis": o.axis,
                "T": o.T,
                "point": None if o.point is None else [o.point[0], o.point[1]],
            },
        }
        for which, R in frames.items():
            a = view.axes_view(body, R)
            out["axes"][which] = {
                "tensor": _cut(a.tensor, scale),
                "snapped": a.snapped,
                "moments": a.moments,
                "note": a.note,
            }
        cases[name] = out
    t = np.linspace(0.0, 5.0, 6)
    drifts = {
        "kept": Drift(t, t * 0.06, t * 2.6, t * 0.01, t * 1e-5, t * 2e-7, 1.0 + t),
        "locked": Drift(t, t * 0.06, np.where(t > 2.5, np.nan, t), t * 0.01, t * 1e-5, t * 2e-7, 1.0 + t),
    }
    cases["notes"] = {
        "components": {
            f"{show} {frame.name} {kicked}": view.components_note(show, frame, kicked)
            for show in range(4)
            for frame in view.FRAMES
            for kicked in (False, True)
        },
        "readouts": [
            view.readout(1.25, np.array([0.5, 2.0, 0.1]), np.array([0.01, 0.06, 0.004]), 0.0612, " Nudged.", 1.0),
            view.readout(0.0, np.zeros(3), np.zeros(3), 0.0),
            view.readout(12.5, np.array([20.0, 0.0, 0.0]), np.array([0.2, 0.0, 0.0]), 2.0, pace=0.4),
        ],
        "drifts": {
            which: {
                "inputs": {
                    f: getattr(d, f) for f in ("t", "matrix", "euler", "quaternion", "orthogonality", "length", "lock")
                },
                "note": view.drift_note(d, 0.0125),
            }
            for which, d in drifts.items()
        },
        "kicks": [[list(view.kick_impulse(axis, 0.02)[0]), view.kick_impulse(axis, 0.02)[1].name] for axis in range(6)],
        "drag_kick": list(view.drag_kick(1.5, np.array([0.1, 0.0, 0.05]), np.array([0.0, 0.02, 0.0]))),
        "sides": [view.side_dragged(0.3, out) for out in (0.05, -0.2, 0.5)],
        "offsets": [
            list(view.offset_dragged(np.array([0.1, 0.0, 0.0]), np.array(m)))
            for m in ([0.05, 0.02, 0.0], [0.6, 0.3, 0.0])
        ],
        "grips": {key: [g.dragged(0.5, d) for d in (-0.3, 0.0, 0.2)] for key, g in view.GRIPS.items()},
    }
    return {"about": "3D rigid body's views (view_models/rigid_body.py, components.py)", "cases": plain(cases)}


def rigid_body_problems() -> dict:
    """3D rigid body's practice problems (`course/rigid_body_trials.PROBLEMS`)."""
    from vib_tutorial.course.rigid_body_trials import PROBLEMS
    from vib_tutorial.view_models.rigid_body import RigidTrial

    def state(setup):
        return RigidTrial("", "", **setup)

    return {
        "about": "3D rigid body's practice problems (course/rigid_body_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, state),
    }


def equations_snapshot() -> dict:
    """The equations at an instant written out (`course/equations_snapshot.py`): a lopsided box's run (a point mass
    off its axes, so its tensor has products) in each of the 3D rigid body's frames, a symmetric one's in its own
    axes, and a frame turning its own way (Ω, ω's Z part); for each, the snapshot's inputs and its rich text."""
    from vib_tutorial.core import rotation as rot
    from vib_tutorial.core.rigid_body import Body, Shape, Tumbler
    from vib_tutorial.course.equations_snapshot import bracket, equation, snapshot_html
    from vib_tutorial.view_models import rigid_body as view

    cases: dict[str, Any] = {}
    note = "AᵀB = Pᵀ, the body's axes in its principal ones: constant, as both turn with it."
    for which, body in (
        ("lopsided", Body(Shape.CUBOID, 1.0, 0.3, 0.2, 0.1, 0.3, (0.1, 0.08, 0.0))),
        ("symmetric", Body(Shape.CYLINDER, 2.0, 0.05, 0.0, 0.2)),
    ):
        tumbler = Tumbler(body, (1.0, 5.0, 0.5))
        run = tumbler.advance(0.2, thin=False)
        t, rows = run.t[:9], view.body_rows(run.q[:9])
        L, tau = run.momentum[:9], np.outer(np.linspace(0.0, 1.0, 9), [0.002, 0.0, -0.001])
        _, P = body.principal()
        frames = view.FRAMES if which == "lopsided" else (view.Axes.BODY,)
        for frame in frames:
            for k in (0, 4, 8):
                axes = view.frame_rows(frame, rows, P)
                turning = rot.Turning.FIXED if frame is view.Axes.SPACE else rot.Turning.BODY
                s = rot.snapshot(t, rows, axes, L, tau, body.inertia(), turning, k, kind=frame)
                cases[f"{which} {frame.name} {k}"] = {
                    "inputs": {"t": t, "body": rows, "axes": axes, "L": L, "tau": tau, "turning": turning.name, "k": k,
                               "inertia": body.inertia(), "where": view.WHERE[frame], "frame_note": note},
                    "html": snapshot_html(s, view.WHERE[frame], frame_note=note),
                }  # fmt: skip
    yaw = 0.3 * t
    axes = np.array([[[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]] for a in yaw])
    s = rot.snapshot(
        t, rows, axes, L, tau, body.inertia(), rot.Turning.OTHER, 4, frame_rate=lambda w: w * [0.0, 0.0, 1.0]
    )
    cases["turning its own way"] = {
        "inputs": {"t": t, "body": rows, "axes": axes, "L": L, "tau": tau, "turning": "OTHER", "k": 4,
                   "inertia": body.inertia(), "where": "in the gimbal's axes", "frame_note": "A turns about Z.",
                   "turning_note": "ω's Z part"},
        "html": snapshot_html(s, "in the gimbal's axes", frame_note="A turns about Z.", turning_note="ω's Z part"),
    }  # fmt: skip
    cases["brackets"] = {
        "html": [
            equation("q =", bracket(np.array([0.9, -0.1, 0.3, 1e-12])), "n̂ =", bracket(np.array([0.0, 2.5e-5, 1.0]))),
            bracket(np.array([[12345.0, 0.0], [0.0, -3.0]]), bold_off_diagonal=True),
            bracket(np.array([[1e-4, 2e-5], [2e-5, 3e-4]]), bold_off_diagonal=True),
        ]
    }
    return {"about": "the equations at an instant written out (course/equations_snapshot.py)", "cases": plain(cases)}


def _pairs(values) -> list:
    """A complex array as [re, im] pairs (the last axis), so a part that is round-off is judged against the whole."""
    a = np.asarray(values, dtype=complex)
    return np.stack([a.real, a.imag], axis=-1).tolist()


def _chains() -> dict:
    """The chains `modal` holds the core to: the default, a graded chain damped out of proportion, one with a mode
    overdamped, one undamped, one with friction, and a free one (its first spring 0)."""
    from vib_tutorial.core import ChainSystem

    return {
        "uniform": ChainSystem.uniform(4),
        "graded": ChainSystem(np.array([1.0, 2.0, 0.5]), np.array([500.0, 300.0, 800.0]), np.array([0.5, 8.0, 0.2])),
        "overdamped": ChainSystem(np.array([1.0, 1.0]), np.array([400.0, 400.0]), np.array([1.0, 100.0])),
        "undamped": ChainSystem(np.array([1.0, 1.5, 2.0]), np.array([300.0, 300.0, 300.0]), np.zeros(3)),
        "friction": ChainSystem(np.array([1.0, 1.0, 1.0]), np.full(3, 400.0), np.full(3, 1.0), np.array([0.5, 0.0, 0.8]), 1.3),
        "free": ChainSystem(np.array([1.0, 2.0]), np.array([0.0, 300.0]), np.array([0.0, 1.0])),
    }  # fmt: skip


def _modal_case(system, free: bool) -> dict:
    from vib_tutorial.core.energy import modal_energies
    from vib_tutorial.core.modal import (
        frf,
        friction_decay,
        friction_zeta,
        modal_analysis,
        modal_coordinate_map,
        transmissibility,
    )
    from vib_tutorial.core.model import drag_shape, element_forces, pluck_shape

    r = modal_analysis(system)
    n = system.n
    rng = np.random.default_rng(7)
    x, v = rng.normal(0.0, 0.01, n), rng.normal(0.0, 0.1, n)
    freqs = np.geomspace(0.3, 15.0, 40)
    case: dict[str, Any] = {
        "modes": [
            {
                "omega_n": m.omega_n,
                "shape": m.shape,
                "mass_normalized": m.shape_mass_normalized,
                "zeta_modal": m.zeta_modal,
                "damped": None if m.damped is None else m.damped.index,
            }
            for m in r.modes
        ],
        "coupling": r.coupling,
        "proportional": r.is_proportional,
        "classical_map": modal_coordinate_map(system, r),
        "friction_decay": friction_decay(system, r),
        "friction_zeta": friction_zeta(system, r, 0.01),
        "x": x,
        "v": v,
        "modal_energies": modal_energies(system, r, x, v),
        "element_forces": list(element_forces(system, x, v)),
        "pluck": pluck_shape(system, n - 1, 0.02),
        "drag": drag_shape(system, x, 0, 0.03),
        "freqs": freqs,
        "frf": _pairs(frf(system, freqs, n - 1)),
        "transmissibility": _pairs(transmissibility(system, freqs)),
    }
    if not free:  # a free chain's λ = 0 is defective: its eigenvectors and V⁻¹ are round-off's to pick
        case["complex_modes"] = [
            {
                "index": m.index,
                "eigenvalue": _pairs(m.eigenvalue),
                "shape": _pairs(m.shape),
                "state_vector": _pairs(m.state_vector),
                "conjugate": m.conjugate,
                "zeta": 0.0 if abs(m.zeta) < 1e-12 else m.zeta,  # an undamped chain's is round-off
                "fd_hz": m.fd_hz,
            }
            for m in r.complex_modes
        ]
        case["overdamped_roots"] = r.overdamped_roots
        case["complex_map"] = modal_coordinate_map(system, r, complex_modes=True)
    return case


def _chain_inputs(s) -> dict:
    return {
        "masses": np.asarray(s.masses, dtype=float).tolist(),
        "stiffness": np.asarray(s.stiffness, dtype=float).tolist(),
        "damping": np.asarray(s.damping, dtype=float).tolist(),
        "friction": np.asarray(s.friction, dtype=float).tolist(),
        "static_ratio": s.static_ratio,
    }


def frf_matrix() -> dict:
    """FRF matrix's core (`core/frf_matrix.py`, `core/force_id.py`): for four of `_chains`, H(ω) and its modal terms
    both ways (each term's label, mode, f, ζ, poles and its H); for two, force identification: the step, the three
    force shapes (the burst from `draws`, NumPy's `default_rng(1).standard_normal`, which the app is given), G for a
    displacement and an acceleration sensor, and from a noisy measurement G's singular values, the L-curve, its
    corner, the discrepancy principle's λ and the solutions Tikhonov and truncated SVD give. Not the singular
    vectors, the data's coefficients on them or the plain inverse: those turn on round-off in the smallest
    singular values, which differs from one LAPACK to another."""
    from vib_tutorial.core import force_id as fid
    from vib_tutorial.core.frf_matrix import frf_matrix, modal_frf_terms
    from vib_tutorial.core.modal import modal_analysis

    chains = _chains()
    freqs = np.geomspace(0.3, 15.0, 25)
    out: dict[str, Any] = {"freqs": freqs.tolist(), "chains": {}}
    for name in ("uniform", "graded", "overdamped", "undamped"):
        s = chains[name]
        r = modal_analysis(s)
        case: dict[str, Any] = {**_chain_inputs(s), "H": _pairs(frf_matrix(s, freqs))}
        for exact in (True, False):
            case["exact" if exact else "classical"] = [
                {
                    "label": t.label,
                    "mode": t.mode,
                    "fn_hz": t.fn_hz,
                    "zeta": 0.0 if abs(t.zeta) < 1e-12 else t.zeta,  # an undamped chain's: round-off
                    "poles": _pairs(t.poles),
                    "H": _pairs(t.evaluate(freqs)),
                }
                for t in modal_frf_terms(s, r, exact)
            ]
        out["chains"][name] = case
    draws = np.random.default_rng(1).standard_normal(2 * fid.SAMPLES)  # two sensors read 600
    out["draws"] = draws.tolist()
    out["force_id"] = {}
    for name, force, sensors in (("uniform", 3, (0,)), ("graded", 0, (2, 1))):
        s = chains[name]
        h = fid.step_for(s)
        case = {**_chain_inputs(s), "h": h, "force": force, "sensors": list(sensors)}
        case["shapes"] = {sh.name: fid.force_history(sh, fid.SAMPLES, h, 0.1).tolist() for sh in fid.SHAPES}
        truth = fid.force_history(fid.Shape.DOUBLE, fid.SAMPLES, h, 0.1)
        for output in fid.OUTPUTS:
            G = fid.markov(s, force, sensors, output, h, fid.SAMPLES)
            p = fid.set_up(G, truth, 0.02)
            curve = fid.l_curve(p)
            lam = fid.discrepancy(p)
            case[output.name] = {
                "G": G[:, :3].tolist(),  # its first columns: the rest are these shifted down
                "y": p.y.tolist(),
                "noise": p.noise,
                "s": p.s.tolist(),
                "lams": curve.lams.tolist(),
                "residual": curve.residual.tolist(),
                "size": curve.size.tolist(),
                "corner": curve.corner,
                "discrepancy": lam,
                "tikhonov": {str(k): fid.tikhonov(p, v).tolist() for k, v in (("corner", curve.corner), ("discrepancy", lam))},
                "tsvd": {str(k): fid.tsvd(p, k).tolist() for k in (10, 40)},
                "error": fid.error(fid.tikhonov(p, curve.corner), truth),
            }  # fmt: skip
        out["force_id"][name] = case
    return finite(out)


FRF_EVERY = 20  # the FRF matrix page's curves: every this many points of the 600 kept


def _frf_curve(values, complex_values, scale: float) -> Any:
    if float(np.nanmax(np.abs(complex_values))) <= 1e-12 * scale:
        return "round-off"
    return values[::FRF_EVERY]


def frf_views() -> dict:
    """FRF matrix's views (`view_models/frf_matrix.py`, `frf_forces.py`): for each state (the opening one, each
    trial's, the classical expansion with modes unticked, the terms shown, an overdamped mode, a free chain), what
    every panel draws from (the terms, the static compliance and its shares), the mode boxes, the grid, the selected
    cell large, the Antiresonances tab; and for the Forces tab's states the force worked back, the L-curve and the
    Picard plot. Curves every `FRF_EVERY`th point; a term that is round-off as "round-off". The plain inverse's
    solution turns on round-off in G's smallest singular values, which differs from one LAPACK to another: for it,
    only what doesn't (the title, the clipped range, what solved it, the decades)."""
    from vib_tutorial.core import force_id as fid
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.course import frf_trials as ft
    from vib_tutorial.view_models import frf_forces as ff
    from vib_tutorial.view_models import frf_matrix as v

    every = FRF_EVERY
    states = {
        "opening": v.FrfTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in ft.TRIALS},
        "classical, modes unticked": v.FrfTrial("", "", output=1, inputs=(3,), expansion=v.Expansion.CLASSICAL,
                                                unticked=(2, 4), quantity=v.Quantity.IMAG),
        "terms shown": v.FrfTrial("", "", show_terms=True, unticked=(3,)),
        "overdamped": v.FrfTrial("", "", output=2, inputs=(0,), damping=(1.0, 120.0, 2.0, 2.0)),
        "free": v.FrfTrial("", "", output=3, inputs=(3,), stiffness=(0.0, 400.0, 400.0, 400.0)),
        "burst, truncated SVD": v.FrfTrial("", "", output=1, inputs=(3,), shape=fid.Shape.BURST, width=0.2,
                                           method=fid.Method.TSVD, keep=30, tab=2),
        "two impacts, Tikhonov": v.FrfTrial("", "", output=0, inputs=(3,), shape=fid.Shape.DOUBLE, noise=5.0, tab=2),
    }  # fmt: skip
    cases: dict[str, Any] = {}
    for name, t in states.items():
        system = t.system()
        result = modal_analysis(system)
        data = v.frf_data(system, result, t.expansion)
        sel = v.selected(data, t.unticked)
        grid = v.grid_view(data, t.quantity, sel, t.show_terms)
        detail = v.detail_view(data, t.quantity, t.output, t.inputs, sel)
        anti = v.antiresonance_view(system, result, data, t.output, t.inputs)
        j, ks = t.output, tuple(sorted(t.inputs))
        cell = data.H[:, j, ks].sum(axis=1)
        cell_scale = float(np.abs(cell).max())
        # each detail curve's complex values: a term's (one force) or a force's sum (several)
        sources = (
            [h[:, j, ks[0]] for h, on in zip(data.term_h, sel) if on]
            if len(ks) == 1
            else [data.term_h[sel].sum(axis=0)[:, j, k] for k in ks]
        )
        out: dict[str, Any] = {
            "state": plain(t),
            "freqs": data.freqs[::every],
            "count": len(data.freqs),
            "terms": [{"label": tm.label, "mode": tm.mode, "fn_hz": tm.fn_hz,
                       "zeta": 0.0 if abs(tm.zeta) < 1e-12 else tm.zeta} for tm in data.terms],
            "roles": list(data.roles),
            "static": data.static,
            "term_static": np.where(np.abs(data.term_static) < 1e-12 * float(np.nanmax(np.abs(data.term_static))),
                                    0.0, data.term_static),
            "note": data.note,
            "items": [list(i) for i in v.mode_items(data)],
            "selected": sel.tolist(),
            "grid": {"title": grid.title, "y_range": list(grid.y_range), "full": grid.full[::every],
                     "total": grid.total[::every],
                     "terms": [None if g is None else [g[0], g[1][::every]] for g in grid.terms]},
            "detail": {
                "header": detail.header,
                "lines": [list(x) for x in detail.lines],
                "worst": None if detail.worst is None else list(detail.worst),
                "panels": [
                    {"quantity": p.quantity.name, "y_range": list(p.y_range), "full": p.full[::every],
                     "total": p.total[::every],
                     "curves": [[c.name, c.role, _frf_curve(c.values, src, cell_scale)]
                                for c, src in zip(p.terms, sources)]}
                    for p in detail.panels
                ],
            },
            "antiresonances": {
                "header": anti.header, "note": anti.note, "zeros": list(anti.zeros),
                "peaks": [list(x) for x in anti.peaks], "y_range": list(anti.y_range),
                "damped_range": list(anti.damped_range), "single": anti.single,
                "terms": [[c.name, c.role, c.values[::every]] for c in anti.terms],
                "total": anti.total[::every], "damped": anti.damped[::every],
            },
        }  # fmt: skip
        if t.tab == 2:
            found = ff.identify(t, system)
            force = ff.force_view(t, found)
            picard = ff.picard_view(t, found)
            curve = ff.lcurve_view(found)
            forces: dict[str, Any] = {
                "h": found.h, "truth": found.truth, "s": found.problem.s, "decades": found.decades,
                "how": ff.how(t, found), "title": force.title,
                "y_range": None if force.y_range is None else list(force.y_range), "smooth": force.smooth,
                "lcurve": {"note": curve.note, "curve": [curve.curve.x, curve.curve.y],
                           "corner": [curve.corner.x, curve.corner.y]},
                "picard": {"note": picard.note, "lam": picard.lam, "top": picard.y_range[1],  # the bottom: G's smallest s, round-off
                           "singular": picard.singular.y, "data": picard.data.y[:20]},
            }  # fmt: skip
            if t.method is not fid.Method.INVERSE:
                forces.update(
                    error=found.error, lam=found.lam, estimate=found.estimate, note=force.note,
                    now=[curve.now.x, curve.now.y],
                )  # fmt: skip
            out["forces"] = forces
        cases[name] = out
    ticks = {f"{lo} {hi} {m}": v.log_ticks(lo, hi, m) for lo, hi, m in ((1e-5, 3e-2, (1,)), (0.2, 15.0, (1, 2, 5)))}
    return plain({"cases": cases, "log_ticks": ticks, "hz_list": [v.hz_list(x) for x in ((1.42,), (1.97, 5.15))]})


def frf_problems() -> dict:
    """FRF matrix's practice problems (`course/frf_trials.PROBLEMS`)."""
    from vib_tutorial.course.frf_trials import PROBLEMS
    from vib_tutorial.view_models.frf_matrix import FrfTrial

    return {"about": "FRF matrix's practice problems (course/frf_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: FrfTrial("", "", **setup))}  # fmt: skip


def modal() -> dict:
    """Simulation & modal analysis's core (`core/modal.py`, `describing.py`, `complex_modes.py`, `presets.py`, and
    `model.py`'s shapes and forces): for each of `_chains`, the undamped modes, the state-space modes, their coupling,
    both modal coordinate maps, friction's decay, the FRF and transmissibility, the modal energies, the element
    forces, a pluck and a drag; friction's describing-function responses; two sweeps (a damper, a spring) and the
    comparison of the exact modes with the approximation; pole matching; and the presets."""
    from vib_tutorial.core.complex_modes import Parameter, compare, match_poles, sweep, sweep_values
    from vib_tutorial.core.describing import friction_frf, friction_transmissibility
    from vib_tutorial.core.identification import complexity
    from vib_tutorial.core.modal import log_decrement, mac, modal_analysis
    from vib_tutorial.core.presets import den_hartog, modal_mass, presets, without_absorber

    chains = _chains()
    out: dict[str, Any] = {
        "chains": {
            name: {
                "masses": s.masses,
                "stiffness": s.stiffness,
                "damping": s.damping,
                "friction": s.friction,
                "static_ratio": s.static_ratio,
                **_modal_case(s, name == "free"),
            }
            for name, s in chains.items()
        }
    }
    assert out["chains"]["overdamped"]["overdamped_roots"], "a mode overdamped"
    freqs = np.geomspace(0.3, 15.0, 40)
    fr = chains["friction"]
    out["describing"] = {}
    for amplitude in (2.0, 6.0):
        for name, resp in (
            ("frf", friction_frf(fr, freqs, 2, amplitude)),
            ("transmissibility", friction_transmissibility(fr, freqs, amplitude * 0.005)),
        ):
            out["describing"][f"{name} {amplitude}"] = {
                "X": _pairs(resp.X), "stuck": resp.stuck.tolist(), "converged": resp.converged.tolist()
            }  # fmt: skip
    graded = chains["graded"]
    out["compare"] = [
        {
            "index": c.index,
            "fn_hz": c.fn_hz,
            "zeta_approx": c.zeta_approx,
            "approx": _pairs(c.approx),
            "exact": None if c.exact is None else _pairs(c.exact),
            "mac": c.mac,
            "mpc": None if c.measures is None else c.measures.mpc,
            "mpd": None if c.measures is None else c.measures.mpd,
        }
        for s in (graded, chains["overdamped"])
        for c in compare(s, modal_analysis(s))
    ]
    out["sweeps"] = {}
    for label, parameter, element, points in (
        ("damper", Parameter.DAMPER, 1, 161),
        ("spring", Parameter.SPRING, 0, 21),
    ):
        values = sweep_values(graded, parameter, element, points)
        sw = sweep(graded, parameter, element, values)
        out["sweeps"][label] = {
            "values": sw.values,
            "poles": _pairs(sw.poles),
            "roots": [list(r) for r in sw.roots],
            "fn": sw.fn,
            "zeta_exact": sw.zeta_exact,
            "zeta_approx": sw.zeta_approx,
            "mpc": sw.mpc,
            "mpd": sw.mpd,
            "peaks": [list(sw.peak(k)) for k in range(graded.n)],
        }
    poles = np.array([-1 + 10j, -0.5 + 31j, -3 + 20j])
    reference = np.array([-0.4 + 30j, -1.2 + 9j, -2 + 21j, -9 + 50j])
    out["match_poles"] = [
        [r.tolist() for r in match_poles(poles, reference)],
        [r.tolist() for r in match_poles(reference, poles)],
    ]
    shape = np.array([1.0, 0.4 - 0.2j, -0.7 + 0.05j, 0.1j])
    c = complexity(shape)
    out["complexity"] = {"shape": _pairs(shape), "mpc": c.mpc, "mpd": c.mpd, "angle": c.angle}
    out["mac"] = mac(shape, np.array([0.9, 0.5, -0.6, 0.0]))
    out["log_decrement"] = [log_decrement(z) for z in (0.0, 0.02, 0.5, 1.0, 1.5, -0.1)]
    out["den_hartog"] = [list(den_hartog(mu)) for mu in (0.01, 0.05, 0.2)]
    out["modal_mass"] = [modal_mass(chains["uniform"], r, 3) for r in range(4)]
    out["presets"] = []
    for p in presets():
        less = without_absorber(p.system)
        out["presets"].append(
            {
                "name": p.name,
                "summary": p.summary,
                "masses": p.system.masses,
                "stiffness": p.system.stiffness,
                "damping": p.system.damping,
                "force": {
                    "target": p.force.target,
                    "kind": p.force.kind.name,
                    "amplitude": p.force.amplitude,
                    "freq_hz": p.force.freq_hz,
                    "base": p.force.base,
                    "base_amplitude": p.force.base_amplitude,
                },
                "absorber": p.absorber,
                "without": None if less is None else less.masses,
            }
        )
    return {"about": "the chain's modal analysis, friction's FRF, sweeps and presets (#689 step 3)", **plain(out)}


def _entry_plain(e) -> dict:
    return {"key": e.key, "shape": _pairs(e.shape), "spin": e.spin, "freq_hz": e.freq_hz, "color": e.color,
            "legend": e.legend, "state0": e.state0, "listed": e.listed}  # fmt: skip


def _frf_plain(curves, every: int) -> list:
    return [
        {
            "magnitude": c.magnitude[::every],
            "phase": None if c.phase is None else c.phase[::every],
            "color": c.color,
            "style": c.style,
            "name": c.name,
        }
        for c in curves
    ]


def sim_views() -> dict:
    """Simulation & modal analysis's views (`view_models/simulation.py`, `damper_sweep.py`): for each state (the
    opening one, each trial's, friction, the ground moving, a free chain), its setup and the state read back, the
    modes both ways, the modal table and note both ways, the Frequency response tab (every `FRF_EVERY`th point) and
    friction's curves, the strip chart's curves and a few rows in each coordinate, the energy, a release, the
    stride and the clock; then the Damping tab, damper values landed, a chain changed, the curves shown."""
    from vib_tutorial.core import friction_zeta, modal_analysis, modal_coordinate_map
    from vib_tutorial.core.presets import without_absorber
    from vib_tutorial.course import sim_trials as st
    from vib_tutorial.view_models import damper_sweep as ds
    from vib_tutorial.view_models import simulation as v

    every = 10
    states = {
        "opening": v.SimTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in st.TRIALS},
        "friction": v.SimTrial("", "", friction=0.5, n=3),
        "ground": v.SimTrial("", "", base=(5.0, 1.6)),
        "free": v.SimTrial("", "", masses=(1.0, 2.0, 1.0), springs=(0.0, 300.0, 300.0), dampers=(0.5, 1.0, 1.0)),
    }
    cases: dict[str, Any] = {}
    rng = np.random.default_rng(3)
    for name, t in states.items():
        system, force = v.setup(t)
        result = modal_analysis(system)
        n = system.n
        zf = friction_zeta(system, result, 0.02) if system.friction.any() else None
        frf = v.frf_view(system, result, force.target, force.base, without_absorber(system), 0.5)
        x, vel = rng.normal(0, 0.01, n), rng.normal(0, 0.1, n)
        e, s_el, g = rng.normal(0, 1, 6), rng.normal(0, 1, 2 * n), rng.normal(0, 0.001, 2)
        maps = {False: modal_coordinate_map(system, result), True: modal_coordinate_map(system, result, True)}
        out: dict[str, Any] = {
            "state": plain(t),
            "system": {"masses": system.masses, "stiffness": system.stiffness, "damping": system.damping,
                       "friction": system.friction},
            "force": {"target": force.target, "kind": force.kind.name, "amplitude": force.amplitude,
                      "freq_hz": force.freq_hz, "sweep": [force.sweep_start_hz, force.sweep_end_hz, force.sweep_time],
                      "base": force.base, "base_amplitude": force.base_amplitude},
            "read_back": plain(v.state_of(system, force, t)),
            "frf": {"freqs": frf.freqs[::every], "count": len(frf.freqs), "curves": _frf_plain(frf.curves, every),
                    "mode_lines": [list(m) for m in frf.mode_lines], "label": frf.label, "title": frf.title,
                    "span": list(frf.span)},
            "x": x, "v": vel, "e": e, "s_el": s_el, "g": g,
            "energy": vars(v.energy_state(system, result, x, vel, float(g[0]), float(g[1]), (0.1, 0.2, 0.03, 0.01))),
            "stride": [v.store_stride(h, 6.0, force) for h in (1e-4, 1e-3)],
        }  # fmt: skip
        if frf.friction is not None:
            f, curves = v.friction_view(frf.friction)
            out["friction"] = {"freqs": f[::every], "curves": _frf_plain(curves, every)}
        for method in v.Method:
            entries = v.mode_entries(result, method)
            table = v.table_view(result, method, zf)
            complex_ = method is v.Method.STATE_SPACE
            out[method.name] = {
                "entries": [_entry_plain(en) for en in entries],
                "table": {"headers": list(table.headers), "rows": [list(r) for r in table.rows],
                          "colors": list(table.colors), "hidden": list(table.hidden)},
                "note": v.modal_note(system, result, method),
                "release": v.release_state(entries[0], 20.0),
                "rotated": _pairs(v.rotate(entries[0], 0.7)),
                "curves": [vars(v.plot_curves(c, k, n, entries)) for c in v.COORDS for k in range(3)],
                "rows": [v.plot_rows(c, k, maps[complex_], x[None], vel[None], np.array([0.4]), e[None], s_el[None],
                                     g[None])(slice(None))[0] for c in v.COORDS for k in range(3)],
            }  # fmt: skip
        cases[name] = out
    swept = {}
    base = ds.ChainSystem.uniform(4)
    record = ds.DamperRecord(0)
    steps = []
    for label, element, values, changed in (
        ("damper 1", 0, (0.5, 2.0, 15.0, 200.0, 1000.0), None),
        ("a spring changed", 0, (5.0, 60.0), 600.0),
        ("damper 3", 2, (1.0, 1000.0), None),
    ):
        system = base.copy()
        if changed is not None:
            system.stiffness[1] = changed
        landing = []
        for c in values:
            s = system.copy()
            s.damping[element] = c
            landing.append(s)
        record, view = ds.update(record, tuple(landing), landing[-1], element, False)
        shown = ds.damping_view(record, landing[-1], element, True)
        steps.append({"label": label, "element": element, "values": values, "changed": changed,
                      "zeta": [list(p.zeta) for p in record.points], "points": len(record.points),
                      "hidden": _damping_plain(view), "shown": _damping_plain(shown)})  # fmt: skip
    swept["steps"] = steps
    swept["locked_hz"] = [list(ds.locked_hz(base, k)) for k in range(4)]
    cases["damping tab"] = swept
    cases["clock"] = [v.clock_text(1.5, 1e-3, None), v.clock_text(12.25, 5e-4, 3.125)]
    cases["drive_hz"] = [
        v.drive_hz(v.ForceSettings(kind=k), on, 2.5) for k in (v.ForceKind.HARMONIC, v.ForceKind.CHIRP, v.ForceKind.STEP)
        for on in (False, True)
    ]  # fmt: skip
    return {"about": "Simulation & modal analysis's views (#689 step 3)", "cases": plain(cases)}


def _damping_plain(view) -> dict:
    return {
        "title": view.title, "x_label": view.x_label, "y_label": view.y_label, "marker": view.marker,
        "x_range": list(view.x_range), "y_range": list(view.y_range), "note": view.note, "empty": view.empty,
        "modes": [{"label": m.label, "role": m.role, "now": list(m.now), "earlier": list(m.earlier),
                   "exact": None if m.exact is None else list(m.exact),
                   "approx": None if m.approx is None else list(m.approx)} for m in view.modes],
    }  # fmt: skip


def sim_problems() -> dict:
    """Simulation & modal analysis's practice problems (`course/sim_trials.PROBLEMS`)."""
    from vib_tutorial.course.sim_trials import PROBLEMS
    from vib_tutorial.view_models.simulation import SimTrial

    def state(setup):
        return SimTrial("", "", **setup)

    return {"about": "Simulation & modal analysis's practice problems (course/sim_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, state)}  # fmt: skip


# ------------------------------------------------------------------ Rigid body on mounts


def _mount_layouts() -> dict:
    """The page's layouts, reaching each coupling: level (tilted, so that no two modes share a frequency: a level
    box's x and y would, and their shapes be any mix), dropped below the center of mass, off center, tilted to the
    focus (the tilt as `plain` writes it, so the native side builds the same box), damped, and a heavier, longer box
    with stiff shear."""
    from vib_tutorial.core.rigid_mounts import Body, Layout

    dropped = Layout(drop=0.08)
    return {
        "level, tilted": Layout(tilt=0.3),
        "dropped": dropped,
        "off center": Layout(offset=0.06, drop=0.03),
        "focused": replace(dropped, tilt=float(f"{dropped.focus_tilt():.10g}")),
        "tilted past the focus, damped": Layout(drop=0.05, tilt=0.6, zeta=0.08),
        "heavy, long, stiff in shear": Layout(Body(45.0, 0.9, 0.4, 0.35), span=0.35, shear_ratio=0.7, drop=0.02),
    }


def _mount_drives() -> dict:
    from vib_tutorial.core.rigid_mounts import Drive, Excitation

    return {
        "unbalance": Drive(),
        "torque, 2nd order": Drive(kind=Excitation.TORQUE),
        "unbalance, crank tilted, spinning": Drive(crank=0.4, at=(0.05, 0.02, 0.12), spin_inertia=0.05),
        "torque, 3rd order, spinning": Drive(kind=Excitation.TORQUE, order=3, torque=6.0, spin_inertia=0.08),
    }


def _mount_layout_case(layout) -> dict:
    from vib_tutorial.core import rigid_mounts as core

    mounts = layout.mounts()
    m = layout.modes()
    point, left = core.elastic_centre(mounts)
    roll, pitch = core.plane_centres(mounts)
    values = {
        core.Sweep.DROP: np.linspace(0.0, 0.15, 5),
        core.Sweep.TILT: np.linspace(0.0, 0.8, 5),
        core.Sweep.OFFSET: np.linspace(-0.1, 0.1, 5),
        core.Sweep.SHEAR: np.linspace(0.1, 1.0, 5),
    }
    sweeps = {}
    for which, v in values.items():
        f, d = core.sweep(layout, which, v)
        sweeps[which.name] = {"values": v, "frequencies": f, "dominant": d}
    q = np.array([0.001, -0.0005, 0.0008, 0.004, -0.003, 0.002])
    out = {
        "K": core.stiffness_matrix(mounts),
        "K_about": core.stiffness_matrix(mounts, (0.02, -0.01, 0.05)),
        "frequencies": m.frequencies,
        "shapes": m.shapes,
        "energy": m.energy,
        "names": [m.name(j) for j in range(6)],
        "dominant": [m.dominant(j) for j in range(6)],
        # to a nanometer: where a center is 0 by symmetry, or none is left, the rest is round-off
        "elastic_centre": {"point": np.round(point, 9), "left": round(left, 9)},
        "plane_centres": {"roll": round(roll, 9), "pitch": np.round(pitch, 9)},
        "roll_centre": layout.roll_centre(),
        "focus_tilt": layout.focus_tilt(),
        "beta": layout.beta(),
        "sweeps": sweeps,
        "corner_motion": core.corner_motion(layout.body, q),
        "torque_roll_axis": core.torque_roll_axis(layout.body, np.array([0.8, 0.0, 0.6])),
    }
    return {"inputs": {"layout": layout, "q": q}, "outputs": out}


def _mount_drive_case(layout, drive) -> dict:
    from vib_tutorial.core import rigid_mounts as core

    rpm = np.linspace(200.0, 4000.0, 24)
    sp = core.spectrum(layout, 0.1, drive, rpm)
    live = core.live_system(layout, drive, drive.rpm)
    spin = core.spinning_modes(layout, drive, drive.rpm)
    loads = core.loads_in_time(
        drive, np.array([150.0, 160.0, 171.0]), np.array([0.0, 1.3, 2.9]), np.array([0.0, 40.0, -25.0])
    )
    out = {
        "frequency": drive.frequency(),
        "load": _complex(drive.load()),
        "gyroscopic": drive.gyroscopic(),
        "spectrum": {"mounts": sp.mounts, "total": sp.total, "applied": sp.applied},
        "participation": core.participation(layout.modes(), drive.load()),
        "live_system": {"A": live.A, "B": live.B, "D": live.D},
        "spinning": {"frequencies": spin.frequencies, "states": _complex(spin.states), "energy": spin.energy,
                     "names": [spin.name(j) for j in range(6)]},
        "loads_in_time": loads,
    }  # fmt: skip
    return {"inputs": {"layout": layout, "drive": drive, "rpm": rpm, "loss": 0.1}, "outputs": out}


def _mount_carries() -> dict:
    from vib_tutorial.core.rigid_mounts import Body, Layout, carry

    base = Layout(drop=0.05)
    z = [0.001, -0.002, 0.0005, 0.003, -0.004, 0.002, 0.05, -0.02, 0.01, 0.3, -0.2, 0.15]
    pairs = {
        "heavier": (base, replace(base, body=replace(base.body, mass=35.0))),
        "lighter": (base, replace(base, body=replace(base.body, mass=12.0))),
        "longer": (base, replace(base, body=replace(base.body, length=0.9))),
        "heavier and squatter": (base, replace(base, body=Body(30.0, 0.6, 0.5, 0.3))),
        "mounts tilted": (base, replace(base, tilt=0.5)),
    }
    return {
        name: {"inputs": {"old": old, "new": new, "z": z}, "outputs": {"z": carry(old, new, np.array(z))}}
        for name, (old, new) in pairs.items()
    }


def _live_mounts(layout, drive, script: list) -> dict:
    """A live box run by `script`: frames of 1/60 s (a number), ("layout", layout), ("drive", drive), ("speed", rpm,
    seconds), ("hold", q), ("let_go",), ("release", mode, size), ("reset",). Its record, books and step at the end,
    and each turn's largest floor force by speed."""
    from vib_tutorial.view_models import live_mounts as lm

    live = lm.LiveMounts(layout, drive)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "layout":
            live.set_layout(step[1])
        elif step[0] == "drive":
            live.set_drive(step[1])
        elif step[0] == "speed":
            live.set_speed(step[1], step[2])
        elif step[0] == "hold":
            live.hold(step[1])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "release":
            live.release(step[1], step[2])
        elif step[0] == "reset":
            live.reset()
    n = live.record.size
    t, y = live.record.t[:n], live.record.y[:n]
    books = {name: getattr(live, name) for name in "t z omega phase target rate held changed_at edits".split()}
    books["ramping"] = live.ramping
    books["step_size"] = live.step_size()
    books["load"] = live.load()
    books["mount_forces"] = live.mount_forces()
    rpm, peak = lm.by_speed(t, y[:, lm.COL["speed"]], y[:, lm.COL["phase"]], y[:, lm.COL["floor"]])
    return {
        "inputs": {"layout": layout, "drive": drive, "script": script},
        "outputs": {"record": record(live), "books": books, "by_speed": {"rpm": rpm, "peak": peak}},
    }


def _live_mounts_scripts() -> dict:
    from vib_tutorial.core.rigid_mounts import Body, Drive, Excitation, Layout

    lay = Layout(drop=0.05, zeta=0.05)
    spin = Drive(spin_inertia=0.05, crank=0.3)
    return {
        "run at speed": (lay, Drive(), [90]),
        "run up from rest, spinning": (lay, spin, [("speed", 0.0, 0.0), 10, ("speed", 2400.0, 1.5), 100]),
        "a heavier box and tilted mounts mid-run": (
            lay,
            Drive(),
            [40, ("layout", replace(lay, body=Body(30.0, 0.6, 0.5, 0.6))), 30, ("layout", replace(lay, tilt=0.4)), 30],
        ),
        "the torque, then the drive changed": (
            lay,
            Drive(kind=Excitation.TORQUE),
            [40, ("drive", Drive(kind=Excitation.TORQUE, torque=20.0, order=3)), 40],
        ),
        "held, let go, released from a mode, run down": (
            replace(lay, zeta=0.02),
            Drive(rpm=0.0),
            [
                ("hold", [0.0, 0.002, 0.0, 0.01, 0.0, 0.0]),
                5,
                ("let_go",),
                30,
                ("release", 3, 0.004),
                40,
                ("speed", 1200.0, 0.0),
                20,
                ("speed", 300.0, 0.5),
                40,
            ],
        ),
        "spinning, released, reset, run again": (
            Layout(zeta=0.03, drop=0.04),
            Drive(spin_inertia=0.1, rpm=3000.0),
            [("release", 4, 0.003), 30, ("reset",), 30],
        ),
    }


def rigid_mounts() -> dict:
    """Rigid body on mounts' core (`core/rigid_mounts.py`) and live box (`view_models/live_mounts.py`): each layout's
    K, modes, elastic centers, closed forms and sweeps; each drive's load, spectrum, live state space and spinning
    modes; `carry` across masses and sizes; and live runs scripted through ramps, live changes, a hold, a released
    mode and a reset."""
    cases: dict[str, Any] = {}
    layouts = _mount_layouts()
    for name, layout in layouts.items():
        cases[f"layout: {name}"] = _mount_layout_case(layout)
    for lname in ("dropped", "off center"):
        for dname, drive in _mount_drives().items():
            cases[f"drive: {lname}, {dname}"] = _mount_drive_case(layouts[lname], drive)
    for name, case in _mount_carries().items():
        cases[f"carry: {name}"] = case
    for name, (layout, drive, script) in _live_mounts_scripts().items():
        cases[f"live: {name}"] = _live_mounts(layout, drive, script)
    return {
        "about": "Rigid body on mounts' core and live box, for native/models' rigid_mounts and live_mounts.",
        "cases": plain(cases),
    }


def _canonical_modes(freqs, columns: list) -> list[int]:
    """The modes' order with each group sharing a frequency (to 1e-9 of it) sorted by its main coordinate: such modes'
    order is round-off's choice (a level box's x and y)."""
    order = list(range(len(freqs)))
    i = 0
    while i < len(order):
        j = i + 1
        while j < len(order) and abs(freqs[j] - freqs[i]) <= 1e-9 * freqs[i]:
            j += 1
        order[i:j] = sorted(order[i:j], key=lambda c: columns[c])
        i = j
    return order


def mounts_views() -> dict:
    """Rigid body on mounts' views (`view_models/mounts.py`): for each state (the opening, each trial, and others
    reaching each branch), the focus note, the modes table at its speed and standing still, the point it lands, the
    Frequencies tab from made-up points with and without the curves, the Elastic center tab and the Floor force tab
    from made-up turns, with and without the theory; then live runs as the page makes them, and the free-body diagram,
    the drawing's magnification and the readout at their end. A group of modes sharing a frequency is sorted by main
    coordinate (`_canonical_modes`)."""
    from vib_tutorial.core.rigid_mounts import Excitation
    from vib_tutorial.course import mounts_trials as mt
    from vib_tutorial.view_models import mounts as view
    from vib_tutorial.view_models.live_mounts import LiveMounts

    states = {
        "opening": view.MountsTrial("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in mt.TRIALS},
        "the torque against the speed, spinning": view.MountsTrial(
            "", "", excitation=Excitation.TORQUE, against=view.Against.SPEED, drop=0.04, crank=20.0
        ),
        "no tilt can focus": view.MountsTrial("", "", drop=0.2, shear_ratio=0.5, against=view.Against.TILT),
        "off center against the offset, no disc": view.MountsTrial(
            "", "", offset=0.05, against=view.Against.OFFSET, spin_inertia=0.0
        ),
        "against the shear, below": view.MountsTrial("", "", drop=0.06, against=view.Against.SHEAR),
    }

    def modes(state, rpm) -> dict:
        m = view.modes_view(state, rpm)
        order = _canonical_modes(m.frequencies, [int(np.argmax(m.energy[:, c])) for c in range(6)])
        return {
            "frequencies": m.frequencies[order],
            "energy": m.energy[:, order],
            "driven": m.driven[order],
            "names": [m.names[c] for c in order],
            "note": m.note,
        }

    def point(p) -> dict:
        order = _canonical_modes(p.frequencies, list(p.dominant))
        return {"x": p.x, "frequencies": [p.frequencies[c] for c in order], "dominant": [p.dominant[c] for c in order]}

    rpm = np.array([300.0, 600.0, 900.0, 1200.0, 2000.0])
    peaks = np.array([[1.0, 1.1, 0.9, 1.2, 4.0], [3.0, 2.5, 3.2, 2.8, 11.0], [9.0, 8.0, 7.5, 8.8, 30.0],
                      [2.0, 2.1, 1.9, 2.2, 8.0], [1.5, 1.4, 1.6, 1.3, 5.5]])  # fmt: skip
    cases: dict[str, Any] = {}
    for name, state in states.items():
        lo, hi = view.AXES[state.against][3]
        others = [view.with_value(state, lo + f * (hi - lo)) for f in (0.2, 0.7)]
        elsewhere = replace(state, mass=state.mass + 10.0)
        made = [view.point(s) for s in (state, *others, elsewhere)]
        if state.against is not view.Against.SPEED:
            made.append(view.point(replace(state, against=view.Against.SPEED)))
        cases[name] = {
            "inputs": {"state": plain(state), "points": [point(p) | {"mine": p.key == view.key(state),
                       "against": p.key[0].name} for p in made], "rpm": plain(rpm), "peaks": plain(peaks)},
            "outputs": plain(
                {
                    "focus_note": view.focus_note(state),
                    "modes": [modes(state, state.rpm), modes(state, 0.0)],
                    "point": point(view.point(state)),
                    "frequencies": [view.frequencies_view(state, made, c) for c in (False, True)],
                    "centre": view.centre_view(state),
                    "force": [
                        view.force_view(state, r, k, th)
                        for r, k, th in ((rpm, peaks, False), (rpm, peaks, True), (np.empty(0), np.empty((0, 5)), True))
                    ],
                }
            ),
        }  # fmt: skip

    scripts = {
        "running at speed, unbalance": (states["opening"], [60]),
        "the torque, spinning": (states["the torque against the speed, spinning"], [45]),
        "held at a corner": (states["opening"], [10, ("hold", [0.002, 0.0, 0.001, 0.0, 0.01, 0.0])]),
        "run up": (view.MountsTrial("", "", drop=0.04), [("speed", 0.0, 0.0), 5, ("speed", 1500.0, 2.0), 30]),
        "standing still, released": (view.MountsTrial("", "", rpm=0.0), [("release", 2, 0.003), 20]),
    }
    for name, (state, script) in scripts.items():
        live = LiveMounts(view.layout(state), view.drive(state))
        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
            elif step[0] == "hold":
                live.hold(step[1])
            elif step[0] == "speed":
                live.set_speed(step[1], step[2])
            elif step[0] == "release":
                live.release(step[1], step[2])
        n = live.record.size
        fb = view.free_body(live)
        cases[f"live: {name}"] = {
            "inputs": {"state": plain(state), "script": script},
            "outputs": plain(
                {
                    "free_body": fb,
                    "magnification": view.magnification(live, live.record.t[:n], live.record.y[:n]),
                    "readout": view.readout(live),
                }
            ),
        }
    return {"about": "Rigid body on mounts' views, for native/models' mounts_views.", "cases": cases}


def mounts_problems() -> dict:
    """Rigid body on mounts' practice problems (`course/mounts_trials.PROBLEMS`)."""
    from vib_tutorial.course.mounts_trials import PROBLEMS
    from vib_tutorial.view_models.mounts import MountsTrial

    def state(setup):
        return MountsTrial("", "", **setup)

    return {
        "about": "Rigid body on mounts' practice problems (course/mounts_trials.PROBLEMS)",
        "cases": _problems(PROBLEMS, state),
    }


def substructure() -> dict:
    """Substructuring's core (`core/substructure.py`, `core/cms_response.py`, `core/back_expansion.py`): for chains
    cut, modes kept and reduced each of the three ways, the modes each substructure may keep, each substructure's
    matrices, its own modes (signs fixed), Ψ, T and reduced matrices, the rigid modes and residual flexibility, the
    assembled model (labels, T, M̂, Ĉ, K̂, frequencies, shapes), its modes paired with the chain's, each component
    mode and the chain mode it becomes, the reduced receptance at the tip and the damping coupling; the cases it
    refuses, with why (the chain with two rigid modes only there: they're a degenerate pair LAPACK picks); and the full chain and reduced model stepped side by side under a step, a harmonic and a
    pulse, with the back expansion's three recoveries and spring forces (a sample in `CMS_EVERY`)."""
    from vib_tutorial.core import ChainSystem, ForceController, ForceKind, ForceSettings
    from vib_tutorial.core import substructure as cs
    from vib_tutorial.core.back_expansion import RecoveryResponse
    from vib_tutorial.core.modal import modal_analysis

    def floating() -> ChainSystem:
        s = ChainSystem.uniform(8)
        s.stiffness[:2] = 0.0
        return s

    chains = {
        "eight": ChainSystem.uniform(8),
        "graded": ChainSystem(
            np.array([1.0, 1.5, 0.8, 2.0, 1.2, 0.9]),
            np.array([400.0, 300.0, 500.0, 250.0, 350.0, 450.0]),
            np.array([0.6, 1.0, 0.4, 2.0, 0.8, 0.5]),
        ),
        "undamped": ChainSystem(np.ones(5), np.full(5, 400.0), np.zeros(5)),
        "floating": floating(),  # two rigid modes, a degenerate pair LAPACK picks: refused only
        "free": ChainSystem(np.ones(6), np.array([0.0, *[400.0] * 5]), np.full(6, 1.0)),  # one rigid mode
    }
    freqs = np.geomspace(0.5, 15.0, 23)

    def opt(z: float | None) -> float:
        return math.nan if z is None else z

    def zeta(z: float | None) -> float:
        """A damping ratio as the fixture holds it: NaN for none, 0 for an undamped chain's round-off."""
        return math.nan if z is None else (0.0 if abs(z) < 1e-12 else z)

    def sub_case(sub) -> dict:
        return {
            "name": sub.name,
            "elements": sub.elements.tolist(),
            "interior": sub.interior.tolist(),
            "boundary": sub.boundary.tolist(),
            "M": sub.M.tolist(),
            "C": sub.C.tolist(),
            "K": sub.K.tolist(),
            "free": sub.free,
            "omegas": sub.omegas.tolist(),
            "Phi": sub.Phi.tolist(),
            "n_kept": sub.n_kept,
            "Psi": sub.Psi.tolist(),
            "T": sub.T.tolist(),
            "M_red": sub.M_red.tolist(),
            "C_red": sub.C_red.tolist(),
            "K_red": sub.K_red.tolist(),
            "n_rigid": sub.n_rigid,
            "G": None if sub.G is None else sub.G.tolist(),
            "damping": list(cs.substructure_damping(sub)),
        }

    cases = []
    for name, interfaces, kept in (
        ("eight", [], [2]),
        ("eight", [3], [1, 1]),
        ("eight", [3], [0, 0]),
        ("eight", [3], [3, 4]),
        ("eight", [1, 4], [1, 2, 1]),
        ("eight", [2, 3], [1, 0, 2]),
        ("graded", [2], [1, 2]),
        ("graded", [1, 3], [1, 1, 1]),
        ("undamped", [2], [1, 1]),
        ("free", [2], [1, 2]),
        ("free", [], [2]),
    ):
        s = chains[name]
        full = modal_analysis(s)
        for method in cs.METHODS:
            ranges = cs.kept_ranges(s, interfaces, method)
            fitted = [int(np.clip(k, lo, hi)) for k, (lo, hi) in zip(kept, ranges)]
            case: dict[str, Any] = {**_chain_inputs(s), "interfaces": interfaces, "kept": fitted, "method": method}
            case["ranges"] = [list(r) for r in ranges]
            try:
                m = cs.component_mode_synthesis(s, interfaces, fitted, method)
            except ValueError as exc:
                case["error"] = str(exc)
                cases.append(case)
                continue
            case |= {
                "subs": [sub_case(sub) for sub in m.substructures],
                "boundary": m.boundary.tolist(),
                "labels": m.labels,
                "T": m.T.tolist(),
                "M": m.M.tolist(),
                "C": m.C.tolist(),
                "K": m.K.tolist(),
                "omegas": m.omegas.tolist(),
                "shapes": m.shapes.tolist(),
                "compare": [
                    [c.index, c.fn_true, opt(c.fn_red), opt(c.mac), zeta(c.zeta_true), zeta(c.zeta_red)]
                    for c in cs.compare_modes(m, full)
                ],
                "red_shapes": [[] if c.shape_red is None else c.shape_red.tolist() for c in cs.compare_modes(m, full)],
                "components": [
                    [c.substructure, c.index, c.fn_hz, zeta(c.zeta), c.kept, c.closest, c.closest_fn_hz, c.share]
                    for c in cs.component_modes(m, full)
                ],
                "component_shapes": [c.shape.tolist() for c in cs.component_modes(m, full)],
                "frf": [[[h.real, h.imag] for h in row] for row in cs.reduced_frf(m, freqs, s.n - 1)],
            }
            cases.append(case)

    refused = []
    for name, interfaces, kept, method in (
        ("eight", [7], [1, 1], "craig-bampton"),
        ("eight", [3], [1], "rubin"),
        ("eight", [3], [1, 1], "guyan"),
        ("floating", [3], [1, 1], "craig-bampton"),
    ):
        try:
            cs.component_mode_synthesis(chains[name], interfaces, kept, method)
        except ValueError as exc:
            refused.append({"chain": name, "interfaces": interfaces, "kept": kept, "method": method, "why": str(exc)})

    runs = []
    for name, interfaces, kept, method, kind, dof in (
        ("eight", [3], [1, 1], "craig-bampton", ForceKind.STEP, None),
        ("eight", [3], [1, 1], "macneal", ForceKind.HARMONIC, None),
        ("graded", [2], [1, 1], "rubin", ForceKind.PULSE, None),
        ("eight", [1, 4], [1, 2, 1], "macneal", ForceKind.STEP, 2),
        ("undamped", [2], [0, 0], "craig-bampton", ForceKind.HARMONIC, 1),
    ):
        s = chains[name]
        m = cs.component_mode_synthesis(s, interfaces, kept, method)
        force = ForceController(ForceSettings(kind=kind, freq_hz=2.5))
        force.switch_on()
        run = RecoveryResponse(m, force, dof)
        rec = run.recovery
        samples = run.record(0.4)
        pick = slice(CMS_EVERY - 1, None, CMS_EVERY)
        r = samples.r[pick]
        boundary = rec.boundary_only(r)
        runs.append(
            {
                **_chain_inputs(s),
                "interfaces": interfaces,
                "kept": kept,
                "method": method,
                "kind": kind.name.lower(),
                "dof": dof,
                "h": run.step_size(),
                "steps": len(samples.t),
                "t": samples.t[pick].tolist(),
                "force": samples.force[pick].tolist(),
                "x_full": samples.x_full[pick].tolist(),
                "r": r.tolist(),
                "x_enhanced": samples.x_enhanced[pick].tolist(),
                "coupled": rec.coupled(r).tolist(),
                "from_boundary": rec.from_boundary(r).tolist(),
                "from_modes": rec.from_modes(r).tolist(),
                "boundary_only": None if boundary is None else boundary.tolist(),
                "springs": rec.spring_forces(rec.coupled(r)).tolist(),
                "owners": [rec.owner(d) for d in range(s.n)],
                "x_reduced_end": run.x_reduced.tolist(),
                "x_enhanced_end": run.x_enhanced.tolist(),
            }
        )
    return plain({"freqs": freqs, "cases": cases, "refused": refused, "runs": runs})


def modal_coupling() -> dict:
    """Modal coupling's core (`core/modal_coupling.py`): for chains of `_chains` split, a mode of each side kept and
    A's mass chosen both ways, each side's modes (their frequencies, Γ, effective and tip masses, modal damping and
    shapes, signed by Γ), the two oscillators, the residual mass, the 2-DOF model's matrices, frequencies, exact
    damping ratios and shapes on the chain, its modes paired with the chain's, the drive-point FRFs (the model's at
    both points, each side's alone) and both sweeps; and the cases it refuses, with why. Not the 2-DOF modes in
    [u_a, u_b] themselves: their signs are LAPACK's."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core import modal_coupling as mc
    from vib_tutorial.core.modal import modal_analysis

    chains = _chains()
    chains["five"] = ChainSystem(
        np.array([1.0, 1.5, 0.8, 2.0, 1.2]), np.array([400.0, 300.0, 500.0, 250.0, 350.0]), np.array([0.6, 1.0, 0.4, 2.0, 0.8])
    )  # fmt: skip
    freqs = np.geomspace(0.5, 12.0, 19)

    def zeta(z: float | None) -> float:
        """A damping ratio as the fixture holds it: NaN for none, 0 for an undamped chain's round-off."""
        return math.nan if z is None else (0.0 if abs(z) < 1e-12 else z)

    def side(sub) -> dict:
        return {
            "omegas": sub.omegas.tolist(),
            "participation": sub.participation.tolist(),
            "effective": sub.effective_masses.tolist(),
            "tip": sub.tip_masses().tolist(),
            "modal_damping": sub.modal_damping.tolist(),
            "zetas": sub.zetas.tolist(),
            "phi": sub.Phi.tolist(),
        }

    cases = []
    for name, split, mode_a, mode_b, a_mass, residual in (
        ("uniform", 2, 0, 0, "tip", True),
        ("uniform", 1, 0, 1, "effective", True),
        ("uniform", 3, 1, 0, "tip", False),
        ("graded", 1, 0, 0, "tip", True),
        ("graded", 2, 1, 0, "effective", False),
        ("undamped", 2, 0, 0, "tip", True),
        ("five", 2, 0, 0, "tip", True),
        ("five", 3, 2, 1, "tip", True),
        ("five", 2, 1, 2, "effective", True),
    ):
        s = chains[name]
        m = mc.coupled_model(s, split, mode_a, mode_b, a_mass, residual)
        case: dict[str, Any] = {
            **_chain_inputs(s),
            "split": split,
            "mode_a": mode_a,
            "mode_b": mode_b,
            "a_mass": a_mass,
            "residual": residual,
            "A": side(m.A),
            "B": side(m.B),
            "osc_a": [m.osc_a.m, m.osc_a.k, m.osc_a.c],
            "osc_b": [m.osc_b.m, m.osc_b.k, m.osc_b.c],
            "m_residual": m.m_residual,
            "M": m.M.tolist(),
            "C": m.C.tolist(),
            "K": m.K.tolist(),
            "omegas": m.omegas.tolist(),
            "zetas": [zeta(z) for z in m.zetas],
            "shapes": m.shapes.tolist(),
            "mass_ratio": m.mass_ratio,
            "freq_ratio": m.freq_ratio,
            "rayleigh_ritz": m.rayleigh_ritz,
            "compare": [
                [c.index, c.fn, zeta(c.zeta), c.full_index, c.fn_full, zeta(c.zeta_full), c.mac]
                for c in mc.compare_coupled(m, modal_analysis(s))
            ],
            "points": {p: mc.point_vector(m, p).tolist() for p in mc.FRF_POINTS},
            "frf": {p: _pairs(mc.coupled_frf(m, freqs, p)) for p in mc.FRF_POINTS},
            "alone": {side_: _pairs(mc.alone_frf(m, freqs, side_)) for side_ in ("A", "B")},
            "sweeps": {},
        }
        for kind in mc.SWEEPS:
            sw = mc.sweep(m, kind, points=25)
            case["sweeps"][kind] = {
                "x": sw.x.tolist(),
                "f_a": sw.f_a.tolist(),
                "f_b": sw.f_b.tolist(),
                "two_dof": sw.two_dof.tolist(),
                "full": sw.full.tolist(),
                "x_now": sw.x_now,
            }
        cases.append(case)
    refused = []
    for name, split, mode_a, mode_b, a_mass in (
        ("uniform", 0, 0, 0, "tip"),
        ("uniform", 4, 0, 0, "tip"),
        ("uniform", 2, 2, 0, "tip"),
        ("uniform", 2, 0, 0, "neither"),
    ):
        s = chains[name]
        try:
            mc.coupled_model(s, split, mode_a, mode_b, a_mass)
        except ValueError as e:
            refused.append(
                {
                    **_chain_inputs(s),
                    "split": split,
                    "mode_a": mode_a,
                    "mode_b": mode_b,
                    "a_mass": a_mass,
                    "why": str(e),
                }
            )
    return plain({"freqs": freqs, "cases": cases, "refused": refused})


COUPLING_EVERY = 6  # the Veering tab's curves every sixth point
CMS_EVERY = 25  # a time response's sample in this many
COUPLING_FRF_EVERY = 50  # the Drive-point FRF tab's


def coupling_views() -> dict:
    """Modal coupling's views (`view_models/coupling.py`): for each state (the opening, each trial's, and others
    reaching each branch: one mass, the residual off, A one mass with its effective mass, B far off, B floating on no
    spring, the free end's FRF, the mass swept), the mode boxes, the three tables, the summary and the
    note, the schematic, the Veering tab (or why there's none), the Mode shapes and Drive-point FRF tabs, and the
    numbers the Matrices tab works out (`course/coupling_matrices.py`'s). Curves every `COUPLING_EVERY`th point (the
    FRF's every `COUPLING_FRF_EVERY`th, and its last)."""
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.course import coupling_trials as ct
    from vib_tutorial.view_models import coupling as v

    def trial(**kw):
        return v.CouplingTrial("", "", **kw)

    states = {
        "opening": trial(),
        **{f"trial: {t.name}": replace(t, predict=None) for t in ct.TRIALS},
        "one mass": trial(masses=(1.0,), springs=(400.0,), dampers=(2.0,)),
        "residual off": trial(**v.chain("light"), residual=False),
        "A one mass, effective": trial(**v.chain("absorber"), split=1, a_mass="effective"),
        "B far off, mode 2": trial(masses=(1.0, 1.0, 0.1, 0.1), springs=(400.0, 400.0, 160.0, 160.0),
                                   dampers=(2.0, 2.0, 0.8, 0.8), mode_b=1),
        "B on no spring": trial(springs=(400.0, 400.0, 0.0, 400.0)),
        "free end's FRF, the mass swept": trial(**v.chain("light"), frf_point="free", sweep="mass"),
        "split clipped, modes clipped": trial(split=9, mode_a=5, mode_b=5),
    }  # fmt: skip

    def rows(rs):
        return [{"cells": [[c.text, c.role or "", c.bold] for c in r.cells], "sub": r.sub, "mode": r.mode} for r in rs]

    def curves(cs, every):
        out = []
        for c in cs:
            idx = list(range(0, len(c.x), every))
            if idx[-1] != len(c.x) - 1:
                idx.append(len(c.x) - 1)
            out.append({"x": np.asarray(c.x)[idx], "y": np.asarray(c.y)[idx], "role": c.role, "width": c.width,
                        "style": c.style, "name": c.name, "points": len(c.x)})  # fmt: skip
        return out

    def steps(model):
        A, B = model.A, model.B
        j, n = model.split, model.system.n
        M, _, K = model.system.matrices()
        phi_a, phi_b = A.Phi[:, model.mode_a], B.Phi[:, model.mode_b]
        tip = phi_a[-1]
        psi_a = phi_a / tip if abs(tip) > 1e-12 else phi_a / np.abs(phi_a).max()
        peak = int(np.argmax(np.abs(phi_b)))
        psi_b = phi_b / phi_b[peak]
        kj = model.system.stiffness[j]
        rhs = np.zeros(n - j)
        rhs[0] = kj
        r_vec = np.linalg.solve(B.K, rhs) if kj > 0 else np.ones(n - j)
        part_b = np.diag(B.M) * r_vec * phi_b
        T = np.zeros((n, 2))
        T[:j, 0] = psi_a if abs(tip) > 1e-12 else 0.0
        rel = B.participation[model.mode_b] * phi_b
        T[j:, 0] = r_vec - rel
        T[j:, 1] = rel
        TM, TK = T.T @ M @ T, T.T @ K @ T
        same = np.allclose(TM, model.M, atol=1e-9 * max(1.0, M.max())) and np.allclose(
            TK, model.K, rtol=1e-9, atol=1e-9 * K.max()
        )
        return {"psi_a": psi_a, "gm_a": float(psi_a @ A.M @ psi_a), "tip": tip, "peak": peak, "psi_b": psi_b,
                "gm_b": float(psi_b @ B.M @ psi_b), "rhs": rhs, "r": r_vec, "part_b": part_b,
                "gamma": float(part_b.sum()), "m_tip": float(A.tip_masses()[model.mode_a]),
                "psi_mr": float(psi_b @ B.M @ r_vec), "gamma_a": float(A.participation[model.mode_a]),
                "T": T, "TM": TM, "TK": TK, "same": bool(same)}  # fmt: skip

    cases = {}
    for name, t in states.items():
        system = t.system()
        c = v.couple(t, modal_analysis(system))
        a_items, b_items = v.mode_choices(c)
        out: dict[str, Any] = {
            "state": {**_chain_inputs(system), "split": t.split, "mode_a": t.mode_a, "mode_b": t.mode_b,
                      "a_mass": t.a_mass, "residual": t.residual, "sweep": t.sweep, "frf_point": t.frf_point},
            "split": c.split, "mode_a": c.mode_a, "mode_b": c.mode_b, "reason": c.reason,
            "choices": [list(a_items), list(b_items)],
            "subsystems": rows(v.subsystem_rows(c)),
            "summary": v.summary(c),
            "note": v.result_note(c),
            "schematic": asdict(v.schematic_view(c)),
        }  # fmt: skip
        if c.model is not None:
            out["oscillators"] = rows(v.oscillator_rows(c.model))
            out["results"] = rows(v.result_rows(c.comparisons))
            veer = v.veering_view(c, t.sweep)
            out["veering"] = veer if isinstance(veer, str) else {
                "kind": veer.kind, "curves": curves(veer.curves, COUPLING_EVERY), "x_now": veer.x_now,
                "now": list(veer.now), "x_range": list(veer.x_range), "y_range": list(veer.y_range),
                "bottom": veer.bottom, "title": veer.title, "note": veer.note}  # fmt: skip
            out["shapes"] = [asdict(p) for p in v.shapes_view(c)]
            frf = v.frf_view(c, t.frf_point)
            assert frf is not None, "a model's FRF"
            out["frf"] = {"freqs": len(frf.freqs), "curves": curves(frf.curves, COUPLING_FRF_EVERY),
                          "lines": list(frf.lines), "title": frf.title}  # fmt: skip
            out["steps"] = steps(c.model)
        cases[name] = out
    return plain({"about": "Modal coupling's views, for native/models' coupling_views.", "cases": cases})


def cms_views() -> dict:
    """Substructuring's views (`view_models/cms.py`): for each state (the opening, each trial's, and others reaching
    each branch: MacNeal keeping every mode, three substructures, a cut at m7, a chain with one rigid mode by Rubin,
    the floating chain Craig–Bampton refuses, three masses, modes kept past what there is), the cuts and modes kept
    fitted, the method's buttons, the kept-mode boxes, the summary, both tables with their headers, the note, the
    schematic, each mode's shape (with the first component mode that becomes it), the FRF (every
    `COUPLING_FRF_EVERY`th point, and its last), the basis, and the three methods compared: the table, its header,
    each method's errors and sweep, and each mode's convergence."""
    from vib_tutorial.core import modal_analysis
    from vib_tutorial.course import cms_trials as ct
    from vib_tutorial.view_models import cms as v

    def trial(**kw):
        return v.CmsTrial("", "", **kw)

    states = {
        "opening": trial(),
        **{f"trial: {t.name}": replace(t, predict=None) for t in ct.TRIALS},
        "MacNeal, every mode": trial(interfaces=(3,), kept=(8,), method="macneal"),
        "three substructures": trial(interfaces=(1, 4), kept=(1, 2, 1)),
        "cut at m7": trial(interfaces=(6,), kept=(1, 0)),
        "one rigid mode, Rubin": trial(masses=(1.0,) * 6, springs=(0.0, *(400.0,) * 5), dampers=(1.0,) * 6,
                                       interfaces=(2,), kept=(1, 2), method="rubin"),
        "floating, Craig–Bampton": trial(**v.chain(floating=True), interfaces=(3,)),
        "three masses": trial(**v.chain(3), interfaces=(1,), kept=(1,)),
        "kept clipped, cuts clipped": trial(interfaces=(3, 9, 3), kept=(9,)),
    }  # fmt: skip

    def rows(rs):
        return [
            {"cells": [[c.text, c.role or "", c.bold, c.tip] for c in r.cells], "sub": r.sub, "mode": r.mode}
            for r in rs
        ]

    def curves(cs, every=1):
        out = []
        for c in cs:
            idx = list(range(0, len(c.x), every))
            if idx[-1] != len(c.x) - 1:
                idx.append(len(c.x) - 1)
            out.append({"x": np.asarray(c.x)[idx], "y": np.asarray(c.y)[idx], "role": c.role, "width": c.width,
                        "style": c.style, "name": c.name, "symbol": c.symbol, "filled": c.filled,
                        "points": len(c.x)})  # fmt: skip
        return out

    cases = {}
    for name, t in states.items():
        system = t.system()
        c = v.reduce(t, modal_analysis(system))
        text = v.method_text(t.method)
        headers, tips = v.comparison_headers(t.method)
        out: dict[str, Any] = {
            "state": {**_chain_inputs(system), "interfaces": list(t.interfaces), "kept": list(t.kept),
                      "method": t.method},
            "interfaces": list(c.interfaces), "ranges": [list(r) for r in c.ranges], "kept": list(c.kept),
            "reason": c.reason,
            "method_text": asdict(text),
            "kept_rows": [asdict(r) for r in v.kept_rows(c)],
            "summary": v.summary(c),
            "comparison_headers": [list(headers), list(tips)],
            "comparisons": rows(v.comparison_rows(c)),
            "component_tips": list(v.component_tips(t.method)),
            "components": rows(v.component_rows(c)),
            "component_note": v.component_note(c),
            "schematic": asdict(v.schematic_view(c)),
        }  # fmt: skip
        shapes = []
        for r in range(len(c.comparisons)):
            comp = next((i for i, k in enumerate(c.components) if k.closest == r + 1), None)
            view = v.shape_view(c, r, comp)
            assert view is not None, "a mode compared"
            shapes.append({"component": comp, "n": view.n, "interfaces": list(view.interfaces),
                           "curves": curves(view.curves), "title": view.title})  # fmt: skip
        out["shapes"] = shapes
        frf = v.frf_view(c)
        out["frf"] = {"freqs": len(frf.freqs), "curves": curves(frf.curves, COUPLING_FRF_EVERY),
                      "lines": list(frf.lines), "span": list(frf.span), "title": frf.title}  # fmt: skip
        basis = v.basis_view(c)
        out["basis"] = None if basis is None else asdict(basis)
        m = v.methods(c)
        out["methods"] = {
            "rows": rows(v.methods_rows(m)),
            "header": v.methods_header(m),
            "errors": [list(e) for e in m.errors],
            "reasons": list(m.reasons),
            "sweeps": [[[n, list(e)] for n, e in points] for points in m.sweeps],
            "convergence": [
                {"curves": curves(cv.curves), "now": curves(cv.now), "ticks": list(cv.ticks), "title": cv.title}
                for cv in (v.convergence_view(m, r) for r in range(len(m.full.modes)))
                if cv is not None
            ],
        }
        cases[name] = out
    return plain({"about": "Substructuring's views, for native/models' cms_views.", "headers": [
        list(v.COMPONENT_HEADERS), list(v.METHODS_HEADERS), list(v.METHODS_TIPS)], "note": v.CONVERGENCE_NOTE,
        "cases": cases})  # fmt: skip


def cms_problems() -> dict:
    """Substructuring's practice problems (`course/cms_trials.PROBLEMS`)."""
    from vib_tutorial.course.cms_trials import PROBLEMS
    from vib_tutorial.view_models.cms import CmsTrial

    return {"about": "Substructuring's practice problems (course/cms_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: CmsTrial("", "", **setup))}  # fmt: skip


def coupling_problems() -> dict:
    """Modal coupling's practice problems (`course/coupling_trials.PROBLEMS`)."""
    from vib_tutorial.course.coupling_trials import PROBLEMS
    from vib_tutorial.view_models.coupling import CouplingTrial

    return {"about": "Modal coupling's practice problems (course/coupling_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: CouplingTrial("", "", **setup))}  # fmt: skip


# ------------------------------------------------------------------ Numerical integration


def _integration_models() -> dict:
    from vib_tutorial.core.integration import Model

    return {
        "default": Model(),
        "damped": Model(mass=2.0, stiffness=300.0, damping=3.0),
        "stiff mode": Model(stiff_hz=40.0),
        "damped, stiff mode": Model(mass=0.5, stiffness=800.0, damping=1.5, stiff_hz=25.0),
    }


def _integration_live(model, h: float | None, script: list) -> dict:
    """A live run scripted by `script`: frames of 1/60 s (a number: how many), ("step", h), ("model", Model),
    ("schemes", a, b) by name, ("alpha", α), ("drive", F, f), ("hold", x), ("let_go",), ("reset",). Its record,
    each slot's steps and the books at the end."""
    from vib_tutorial.core.integration import Scheme
    from vib_tutorial.view_models import live_integration as li

    live = li.LiveIntegration(model, h)
    for step in script:
        if isinstance(step, int):
            for _ in range(step):
                live.advance(1 / 60)
        elif step[0] == "step":
            live.set_step(step[1])
        elif step[0] == "model":
            live.set_model(step[1])
        elif step[0] == "schemes":
            live.set_schemes((Scheme[step[1]], Scheme[step[2]]))
        elif step[0] == "alpha":
            live.set_alpha(step[1])
        elif step[0] == "drive":
            live.set_drive(li.Drive(step[1], step[2]))
        elif step[0] == "hold":
            live.hold(step[1])
        elif step[0] == "let_go":
            live.let_go()
        elif step[0] == "reset":
            live.reset()
    steps = []
    for i, b in enumerate(live.steps):
        n = b.size
        run = live.runs[i]
        steps.append(
            {
                "t": b.t[:n:EVERY],
                "columns": b.y[:n:EVERY],
                "size": n,
                "since_change": int(live.since_change(i)[0].size),
                "x": None if run is None else run.x,
                "v": None if run is None else run.v,
            }
        )
    books = {
        "t": live.t,
        "h": live.h,
        "x": live.x,
        "true_state": live.true_state(live.t)[0],
        "swing": live.swing,
        "held": live.held,
        "edits": live.edits,
        "changed_at": live.changed_at,
        "blew_at": live.blew_at,
        "size": live.record.size,
    }
    script_plain = [s if isinstance(s, int) or s[0] != "model" else ("model", asdict(s[1])) for s in script]
    return {
        "inputs": {"model": model, "h": h, "script": script_plain},
        "outputs": {"record": record(live), "steps": steps, "books": books},
    }


def integration() -> dict:
    """Numerical integration's core (`core/integration.py`) and live run (`view_models/live_integration.py`): each
    model's matrices, first-order form and frequencies; the closed form from a state under a force at a phase, and
    `exact`; every scheme simulated on each model, free and driven, at a fine and a coarse step (central difference
    and Euler blowing up); the amplification matrix and `spectral` at several Ω, ζ and α, `spectral_curves` and
    `stable_limit`; and live runs scripted through Δt changed, live changes of m, k, c and the stiff mode, schemes
    swapped, α, the drive, a pluck, a reset and a run blowing up."""
    from vib_tutorial.core import integration as ci
    from vib_tutorial.view_models.live_integration import period

    cases: dict[str, Any] = {}
    models = _integration_models()
    taus = np.linspace(0.0, 0.4, 9)
    for name, m in models.items():
        M, C, K = m.matrices()
        A, B = m.state_space()
        n = m.n
        z0 = np.concatenate([np.full(n, 0.01), np.full(n, -0.05)])
        out: dict[str, Any] = {
            "M": M,
            "C": C,
            "K": K,
            "A": A,
            "B": B,
            "frequencies_hz": m.frequencies_hz(),
            "period": period(m),
            "closed_form": ci.closed_form(m, z0, 2.0, 3.5, 0.7, taus),
            "closed_form_free": ci.closed_form(m, z0, 0.0, 3.5, 0.0, taus),
            "exact": ci.exact(m, ci.Load(0.01, 1.5, 2.5), taus),
        }
        T = period(m)
        sims = {}
        for scheme in ci.SCHEMES:
            for label, h, steps in (("fine", T / 40, 120), ("coarse", T / 2.5, 40)):
                for load_name, load in (("free", ci.Load()), ("driven", ci.Load(0.0, 2.0, 1.3))):
                    sims[f"{scheme.name} {label} {load_name}"] = ci.simulate(scheme, m, load, h, steps, -0.1, 1e3)
        out["simulate"] = sims
        cases[f"model: {name}"] = {"inputs": {"model": m, "z0": z0, "taus": taus}, "outputs": out}
    omegas = [0.05, 0.3, 1.0, 1.9, 2.5, 3.2, 6.0, 20.0]
    spec = {}
    for scheme in ci.SCHEMES:
        for zeta in (0.0, 0.05):
            for alpha in (-0.1, -0.3):
                if alpha != -0.1 and scheme is not ci.Scheme.HHT:
                    continue
                key = f"{scheme.name} zeta={zeta} alpha={alpha}"
                spec[key] = {
                    "amplification": [ci.amplification(scheme, o, zeta, alpha) for o in omegas],
                    "spectral": [_tidy_spectral(ci.spectral(scheme, o, zeta, alpha)) for o in omegas],
                    "curves": [
                        _round_off(c) for c in ci.spectral_curves(scheme, np.geomspace(0.01, 30.0, 25), zeta, alpha)
                    ],
                    "stable_limit": ci.stable_limit(scheme, zeta, alpha),
                    "newmark": ci.newmark_parameters(scheme, alpha),
                }
    cases["spectral"] = {"inputs": {"omegas": omegas}, "outputs": spec}
    cases["stable limits"] = {
        "inputs": {},
        "outputs": {s.name: ci.STABLE_LIMIT[s] for s in ci.SCHEMES},
    }
    for name, (m, h, script) in _integration_scripts().items():
        cases[f"live: {name}"] = _integration_live(m, h, script)
    return {
        "about": "Numerical integration's core and live run, for native/models' integration and live_integration.",
        "cases": plain(cases),
    }


def _medium(kind: str, length: float, left: str, right: str, **more) -> Any:
    from vib_tutorial.core.continuum import Continuum, End, Kind

    return Continuum(Kind(kind), length, End(left), End(right), **more)


def _signed(shape) -> np.ndarray:
    """A mode shape with a sign no round-off picks: positive against fixed, irregular weights (a shape scaled by its
    largest deflection takes its sign from whichever of two mirror-image nodes rounds larger)."""
    shape = np.asarray(shape, dtype=float)
    weights = 1.0 / (np.arange(shape.size) + 1.3)
    return -shape if shape @ weights < 0 else shape


def _shown_order(p: float | None) -> float | None:
    """The convergence's order as the page shows it, to one decimal: it is fitted to the finest meshes' errors,
    which each BLAS rounds its own way in the third."""
    return None if p is None else round(p, 1)


def continuum() -> dict:
    """Continuous systems' string, bar and beam (`core/continuum.py`) and thick beams and plates
    (`core/beams_plates.py`): each medium's rigidity, speed and exact modes; the beam's roots for every pair of
    ends (240 of one, the page's count); each kind's element matrices and dispersion in each scheme; meshes' modes
    (a shape where its frequency is single), a shape between the nodes, the errors, the convergence and its order;
    Timoshenko's and the other theories' branches; the rectangle's modes, and the clamped circle's roots, modes and
    radial shapes. Errors under 1e-12 are written as 0 (round-off), a shape with a sign of its own (`_signed`) and
    the convergence's order as the page shows it."""
    from vib_tutorial.core import beams_plates as bp
    from vib_tutorial.core import continuum as cc

    def medium(c) -> dict:
        return {
            "kind": c.kind.value,
            "length": c.length,
            "left": c.left.value,
            "right": c.right.value,
            "tension": c.tension,
            "line_density": c.line_density,
            "modulus": c.modulus,
            "density": c.density,
            "width": c.width,
            "depth": c.depth,
        }

    media = {
        "string fixed-fixed": _medium("String", 0.648, "Fixed", "Fixed", tension=73.0, line_density=6.4e-3),
        "string fixed-free": _medium("String", 1.0, "Fixed", "Free"),
        "bar free-free": _medium("Bar", 2.0, "Free", "Free", width=0.03, depth=0.02),
        "bar fixed-free": _medium("Bar", 1.0, "Fixed", "Free", width=0.02, depth=0.02),
        "beam clamped-free": _medium("Beam", 0.3, "Clamped", "Free", width=0.025, depth=0.001),
        "beam free-free": _medium("Beam", 0.3, "Free", "Free", modulus=69e9, density=2700.0, width=0.04, depth=0.012),
        "beam pinned-pinned": _medium("Beam", 1.0, "Pinned", "Pinned", width=0.05, depth=0.01),
        "beam pinned-free": _medium("Beam", 0.8, "Pinned", "Free"),
        "beam clamped-pinned": _medium("Beam", 1.2, "Clamped", "Pinned"),
        "beam clamped-clamped": _medium("Beam", 0.5, "Clamped", "Clamped"),
    }
    cases: dict[str, Any] = {}
    for name, c in media.items():
        out: dict[str, Any] = {
            "rigidity": c.rigidity,
            "mass_per_length": c.mass_per_length,
            "speed": c.speed,
            "rigid_modes": c.rigid_modes,
            "exact_wavenumbers": c.exact_wavenumbers(8),
            "exact_hz": c.exact_hz(8),
        }
        kappa = np.linspace(0.5, 30.0, 13)
        out["omega"] = c.omega(kappa)
        for scheme in cc.SCHEMES:
            h = c.length / 10
            ke, me = cc.element_matrices(c, h, scheme)
            out[f"elements {scheme.value}"] = {"K": ke, "M": me}
            out[f"dispersion {scheme.value}"] = cc.dispersion(c, h, scheme, np.linspace(0.0, math.pi / h, 9))
            if c.kind is not cc.Kind.BEAM:
                out[f"string_dispersion {scheme.value}"] = cc.string_dispersion(
                    c, h, scheme, np.linspace(0.1, math.pi / h, 9)
                )
            for n in (1, 3, 8):
                model = cc.FEModel(c, n, scheme)
                hz, shapes = model.modes()
                single = [j for j in range(hz.size) if np.sum(np.abs(hz - hz[j]) <= 1e-9 * max(hz[j], 1.0)) == 1]
                exact, err = cc.errors(model)
                last = _signed(shapes[:, -1]) if hz.size else None
                out[f"mesh {scheme.value} {n}"] = {
                    "hz": _round_off(hz, 1e-6),
                    "single": single,
                    "shapes": [_round_off(_signed(shapes[:, j])) for j in single],
                    "free_dofs": model.free_dofs(),
                    "field": _round_off(model.field(last, np.linspace(0.0, c.length, 11))) if last is not None else [],
                    "deflections": _round_off(model.deflections(last)) if last is not None else [],
                    "exact": exact,
                    "errors": _round_off(err),
                }
            for mode in (1, 2, 3):
                counts, errs = cc.convergence(c, scheme, mode)
                out[f"convergence {scheme.value} {mode}"] = {
                    "counts": counts,
                    "errors": errs,
                    "order": _shown_order(cc.order(counts, errs)),
                }
        cases[name] = {"inputs": medium(c), "outputs": out}
    ends = {"Clamped": cc.End.CLAMPED, "Pinned": cc.End.PINNED, "Free": cc.End.FREE}
    roots = {f"{a} {b}": cc._beam_roots(ends[a], ends[b], 10) for a in ends for b in ends}
    roots["Clamped Free 240"] = cc._beam_roots(cc.End.CLAMPED, cc.End.FREE, 240)
    roots["Free Free 240"] = cc._beam_roots(cc.End.FREE, cc.End.FREE, 240)
    beam = bp.Beam(1.0, 0.1, 0.05, bp.Material())
    ks = np.array([0.5, 3.0, 10.0, 31.4, 100.0, 300.0])
    theories = {t.name: bp.beam_omega(beam, ks, t) for t in bp.THEORIES}
    theories["TIMOSHENKO upper"] = bp.beam_omega(beam, ks, bp.Theory.TIMOSHENKO, 1)
    theories["frequencies"] = bp.beam_frequencies(beam, 6, bp.Theory.TIMOSHENKO)
    rect = bp.Plate(0.6, 0.4, 0.003, bp.Material())
    circ = bp.Plate(0.25, 0.25, 0.002, bp.Material(69e9, 0.33, 2700.0), circular=True)
    modes = bp.circular_modes(circ, 120)
    plates = {
        "rigidity": rect.rigidity,
        "scale": rect.scale,
        "rect": [[p.m, p.n, p.freq_hz] for p in bp.rect_modes(rect, 30)],
        "circular_roots": {str(n): bp.circular_roots(n, 5) for n in range(5)},
        "circular": [[p.m, p.n, p.freq_hz, p.root] for p in modes],
        "radial": [
            [
                float(v)
                for v in (
                    scipy.special.jv(p.m, p.root * r)
                    - scipy.special.jv(p.m, p.root) / scipy.special.iv(p.m, p.root) * scipy.special.iv(p.m, p.root * r)
                    for r in np.linspace(0.0, 1.0, 6)
                )
            ]
            for p in modes[::10]
        ],
    }
    cases["beam roots"] = {"inputs": {}, "outputs": roots}
    cases["beams and plates"] = {"inputs": {}, "outputs": {"theories": theories, "plates": plates}}
    return {"about": "Continuous systems' media, meshes, beams and plates", "cases": plain(cases)}


def continuum_bodies() -> dict:
    """Continuous systems' live bodies (`core/continuum_bodies.py`): each medium's unit shapes (κL, how many are
    rigid, and every 40th mode's shape with a sign of its own), its ω in each theory, its support shape and static
    shapes; the continuum, the meshes (lumped, consistent, a lumped beam, two masses a cell, a joint, a matched end)
    and the plates (rectangular, circular) run from a held shape, then driven, then the drive changed, their outputs
    sampled; each mesh's matrices; the waveguide (a matched end, a joint) stepped; `wavenumber` on made-up patterns
    and the two-mass chain's dispersion."""
    from vib_tutorial.core import beams_plates as bp
    from vib_tutorial.core import continuum as cc
    from vib_tutorial.core import continuum_bodies as cb

    cases: dict[str, Any] = {}
    s = cb.s_grid()
    every = slice(None, None, 40)
    cols = np.arange(0, s.size, 40)
    times = np.array([0.0, 0.01, 0.05, 0.2])

    def run(body, coords_of, drive_of, cols) -> dict:
        """Started at 0 from `coords_of(body, t)`, driven from 0.2 s, the drive doubled at 0.5 s."""
        out: dict[str, Any] = {}
        body.start(0.0, *coords_of(body, 0.0))
        out["free"] = body.outputs_many(times, cols)
        body.set_drive(0.2, drive_of(body, 1.0), 0.0)
        u, w = body.outputs(0.35)
        out["driven"] = [u[cols], w[cols]]
        body.set_drive(0.5, drive_of(body, 2.0), float(body.theta(0.5)))
        u, w = body.outputs(0.6)
        out["doubled"] = [u[cols], w[cols]]
        out["later"] = body.outputs_many(np.array([0.7, 0.9]), cols)
        return out

    media = {
        "string fixed-fixed": _medium("String", 1.0, "Fixed", "Fixed"),
        "string fixed-free": _medium("String", 1.0, "Fixed", "Free"),
        "string free-fixed": _medium("String", 1.0, "Free", "Fixed"),
        "bar free-free": _medium("Bar", 1.0, "Free", "Free", width=0.02, depth=0.02),
        "beam clamped-free": _medium("Beam", 1.0, "Clamped", "Free", width=0.02, depth=0.01),
        "beam pinned-pinned": _medium("Beam", 1.0, "Pinned", "Pinned", width=0.02, depth=0.05),
        "beam free-free": _medium("Beam", 1.0, "Free", "Free", width=0.02, depth=0.01),
        "beam free-clamped": _medium("Beam", 1.0, "Free", "Clamped", width=0.02, depth=0.01),
    }
    for name, c in media.items():
        roots, shapes, rigid = cb.unit_shapes(c.kind, c.left, c.right)
        out: dict[str, Any] = {
            "roots": roots[::20],
            "rigid": rigid,
            "shapes": [_signed(row[every]) for row in shapes[::40]],
            "support": None if (sh := cb.support_shape(c)) is None else sh[every],
            "impedance": [cb.impedance(c, w) for w in (10.0, 300.0)],
            "static": {str(at): _round_off(cb.static_shape(c, at)[every]) for at in (0.0, 0.3, 1.0)},
        }
        theories = (
            (bp.Theory.EULER, bp.Theory.TIMOSHENKO, bp.Theory.RAYLEIGH)
            if c.kind is cc.Kind.BEAM
            else (bp.Theory.EULER,)
        )
        out["omega"] = {t.name: cb.continuum_omega(c, t)[::20] for t in theories}
        body = cb.continuum_body(c, 0.02, bp.Theory.TIMOSHENKO if c.kind is cc.Kind.BEAM else bp.Theory.EULER)
        f1 = float(body.omega[body.omega > 0][0])
        held = 0.01 * cb.static_shape(c, 0.3)
        out["run"] = run(
            body,
            lambda b, t, c=c, held=held: cb.continuum_coords(b, c, held, np.zeros_like(held), t),
            lambda b, k, c=c, f1=f1: cb.continuum_forcing(b, c, 0.002 * k, 1.3 * f1),
            cols,
        )
        cases[f"continuum: {name}"] = {"inputs": {"medium": _medium_plain(c)}, "outputs": out}
    meshes = {
        "string lumped": (media["string fixed-fixed"], cb.MeshSpec(12)),
        "string consistent": (media["string fixed-free"], cb.MeshSpec(10, cc.Scheme.CONSISTENT)),
        "string pushed": (media["string free-fixed"], cb.MeshSpec(9, cc.Scheme.MIXED)),
        "bar free-free": (media["bar free-free"], cb.MeshSpec(8)),
        "beam lumped": (media["beam clamped-free"], cb.MeshSpec(8)),
        "beam consistent": (media["beam pinned-pinned"], cb.MeshSpec(6, cc.Scheme.CONSISTENT)),
        "two masses a cell": (media["string fixed-fixed"], cb.MeshSpec(16, cell_ratio=3.0)),
        "a joint": (media["string fixed-fixed"], cb.MeshSpec(12, joint_at=0.5, joint_ratio=2.0)),
        "a matched end": (media["string fixed-fixed"], cb.MeshSpec(10, matched=True)),
        "a matched end, pushed": (media["string free-fixed"], cb.MeshSpec(10, matched=True)),
    }
    for name, (c, spec) in meshes.items():
        mesh = cb.Mesh(c, spec)
        body = cb.mesh_body(mesh, 0.02)
        omega = mesh_omega = None
        if isinstance(body, cb.ModalBody):
            mesh_omega = body.omega
            omega = float(body.omega[body.omega > 0][0])
        else:
            omega = float(np.min(np.abs(body.lam.imag)[np.abs(body.lam.imag) > 1e-9]))
        held = 0.01 * cb.static_shape(c, 0.3)
        full = cb.mesh_field_from(c, mesh, s, held)
        dof_cols = np.arange(mesh.size)
        out = {
            "a": mesh.a,
            "o": mesh.o,
            "K": mesh.k,
            "M": mesh.m,
            "C": mesh.c,
            "ta": mesh.ta,
            "ty": mesh.ty,
            "support_force": mesh.support_force(40.0),
            "field": full,
            "curve": cb.dof_curve(mesh, full, s[every]),
            "omega": None if mesh_omega is None else _round_off(mesh_omega, 1e-6),
            "run": run(
                body,
                lambda b, t, mesh=mesh, full=full: cb.mesh_coords(b, mesh, full, np.zeros_like(full)),
                lambda b, k, mesh=mesh, omega=omega: cb.mesh_forcing(b, mesh, 0.002 * k, 1.3 * omega),
                dof_cols,
            ),
        }
        if mesh.shaken is None:
            out["push_force"] = mesh.push_force(40.0)
        spec_plain = {
            "elements": spec.elements,
            "scheme": spec.scheme.value,
            "cell_ratio": spec.cell_ratio,
            "joint_at": spec.joint_at,
            "joint_ratio": spec.joint_ratio,
            "matched": spec.matched,
        }
        cases[f"mesh: {name}"] = {"inputs": {"medium": _medium_plain(c), "spec": spec_plain}, "outputs": out}
    for name, (c, spec) in {
        "matched": (media["string fixed-fixed"], cb.MeshSpec(10, matched=True)),
        "a joint": (_medium("String", 1.0, "Fixed", "Free"), cb.MeshSpec(12, joint_at=0.4, joint_ratio=3.0)),
        "pushed": (media["string free-fixed"], cb.MeshSpec(10)),
    }.items():
        g = cb.Waveguide(c, spec)
        u0 = np.interp(g.x / c.length, s, 0.01 * cb.static_shape(c, 0.3))
        g.start(0.0, u0, np.zeros_like(u0))
        g.set_drive(
            0.0,
            cb.Forcing(0.002, 2 * math.pi * 30.0, np.zeros(1, dtype=complex), support=c.left is not cc.End.FREE),
            0.0,
        )
        g.steps(0.013)
        u1, v1 = g.fields()
        g.set_drive(
            g.t,
            cb.Forcing(0.004, 2 * math.pi * 45.0, np.zeros(1, dtype=complex), support=c.left is not cc.End.FREE),
            float(g.theta(g.t)),
        )
        g.steps(0.031)
        u2, v2 = g.fields()
        pick = slice(None, None, 50)
        cases[f"waveguide: {name}"] = {
            "inputs": {
                "medium": _medium_plain(c),
                "spec": {
                    "elements": spec.elements,
                    "joint_at": spec.joint_at,
                    "joint_ratio": spec.joint_ratio,
                    "matched": spec.matched,
                },
            },
            "outputs": {
                "tau": g.tau,
                "cells": g.x.size,
                "junction": g.junction,
                "x": g.x[pick],
                "t": g.t,
                "first": [u1[pick], v1[pick]],
                "second": [u2[pick], v2[pick]],
            },
        }
    for name, plate in {
        "rectangle": bp.Plate(0.6, 0.4, 0.003, bp.Material()),
        "circle": bp.Plate(0.3, 0.3, 0.002, bp.Material(), circular=True),
    }.items():
        grid = cb.plate_grid(plate)
        body = cb.plate_body(plate, 0.02)
        at = (0.25 * plate.a, 0.1 * plate.b) if not plate.circular else (0.1 * plate.a, -0.2 * plate.a)
        held = 0.003 * cb.plate_static(body, grid, *at)
        pick = np.arange(0, held.size, 37)
        other = bp.Plate(plate.a * 1.3, plate.b * 0.9, plate.thickness, plate.material, plate.circular)
        out = {
            "x": grid.x,
            "y": grid.y,
            "inside": grid.inside.ravel(),
            "omega": body.omega[::10],
            "drive_force": cb.drive_force(body, grid, *at),
            "static": _round_off(held[pick] / 0.003),
            "resampled": _round_off(cb.plate_resample(held, grid, plate, cb.plate_grid(other), other)[::23]),
            "run": run(
                body,
                lambda b, t, grid=grid, plate=plate, held=held: cb.plate_coords(
                    b, plate, grid, held, np.zeros_like(held)
                ),
                lambda b, k, grid=grid, at=at, f1=float(body.omega[0]): cb.plate_forcing(
                    b, grid, at, 0.001 * k, 1.3 * f1
                ),
                pick,
            ),
        }
        cases[f"plate: {name}"] = {
            "inputs": {"a": plate.a, "b": plate.b, "thickness": plate.thickness, "circular": plate.circular, "at": at},
            "outputs": out,
        }
    patterns = {}
    xs = np.arange(30) * 0.05
    for label, a, terms in (
        ("traveling", np.exp(1j * 7.0 * xs), 3),
        ("standing", np.sin(5.0 * xs + 0.3) + 0j, 3),
        ("evanescent", np.exp(-4.0 * xs) * (-1.0) ** np.arange(30) + 0j, 3),
        ("still", np.zeros(30, dtype=complex), 3),
        ("beam", np.sin(6.0 * xs) + 0.3 * np.exp(-6.0 * xs) + 0j, 5),
        ("beam traveling", np.exp(1j * 9.0 * xs) + 0.2 * np.exp(-9.0 * xs), 5),
        ("beam evanescent", np.exp(-3.0 * xs) + 0.5 * np.exp(-7.0 * xs) + 0j, 5),  # one alone underdetermines it
    ):
        a = np.array(finite(a.real.tolist())) + 1j * np.array(finite(a.imag.tolist()))  # as written: measured as kept
        for stride in (1, 2):
            w = cb.wavenumber(a, 0.05, terms, stride)
            patterns[f"{label} {stride}"] = {
                "amplitudes": a,
                "terms": terms,
                "stride": stride,
                "found": None if w is None else [w.kappa, w.travels],
            }
    c = media["string fixed-fixed"]
    q = np.linspace(0.0, math.pi / (2 * 0.05), 9)
    cases["wavenumbers"] = {
        "inputs": {},
        "outputs": {
            "patterns": patterns,
            "diatomic": cb.diatomic_dispersion(c, 0.05, 3.0, q),
            "far_side": [_medium_plain(cb.far_side(c, 2.0)), _medium_plain(cb.far_side(media["bar free-free"], 2.0))],
        },
    }
    return {"about": "Continuous systems' live bodies", "cases": plain(cases)}


def live_continuum() -> dict:
    """Continuous systems' live run (`view_models/live_continuum.py`), as scripts of actions (hold, let go, tap,
    advance, a new drive, a new setup, run until a point lands, one 1/60 s frame of the page's pace at a time), with
    after each the time, both bodies' fields (every 40th point along s, every 37th of a plate's grid; the mesh's every
    DOF), which windows have landed and the points landed so far: a pluck, a tap, live changes (heavier, tauter,
    longer, a new mesh, a free end, a new kind), a drive changed while it runs, points landing (a string, a matched
    one and a new mesh beside it, a consistent beam mesh on its second branch, two masses a cell in the gap), a joint's
    waveguide held and tapped, a thick beam pushed, and the plates held, tapped, pushed and stretched."""
    from vib_tutorial.core import continuum_bodies as cb
    from vib_tutorial.core.beams_plates import Plate, Theory
    from vib_tutorial.core.continuum import PRESETS, Scheme, dispersion
    from vib_tutorial.view_models.live_continuum import Drive, LiveContinuum, Setup, pace

    string = _medium("String", 1.0, "Fixed", "Fixed", tension=100.0, line_density=0.01)
    beam = PRESETS[4].continuum

    def plain_setup(st) -> dict:
        m = st.medium
        medium = (
            {"plate": {"a": m.a, "b": m.b, "thickness": m.thickness, "circular": m.circular}}
            if isinstance(m, Plate)
            else _medium_plain(m)
        )
        spec = st.mesh
        return {
            "medium": medium,
            "mesh": {
                "elements": spec.elements,
                "scheme": spec.scheme.value,
                "cell_ratio": spec.cell_ratio,
                "joint_at": spec.joint_at,
                "joint_ratio": spec.joint_ratio,
                "matched": spec.matched,
            },
            "theory": st.theory.name,
            "damping": st.damping,
            "poisson": st.poisson,
        }

    def plain_drive(d) -> dict:
        return {"amplitude": d.amplitude, "freq_hz": d.freq_hz, "at": list(d.at)}

    def checkpoint(live) -> dict:
        u, v = live.continuum_fields()
        step = 37 if live.setup.plate else 40
        out: dict[str, Any] = {
            "t": live.t,
            "continuum": [_round_off(u[::step], 1e-15), _round_off(v[::step], 1e-12)],
            "landed": [live.windows["continuum"].landed, live.windows["mesh"].landed],
            "points": [[p.freq_hz, p.kappa, p.body, p.travels] for p in live.recorder.points],
            "edits": list(live.edits),
        }
        if live.mesh is not None:
            x, w = live.mesh_fields()
            out["mesh"] = [_round_off(x, 1e-15), _round_off(w, 1e-12)]
        return out

    def play(setup, drive, actions) -> dict:
        live = LiveContinuum(setup, drive)
        steps = []
        for act in actions:
            kind = act["do"]
            result: Any = None
            if kind == "hold":
                at = act["at"][0] if len(act["at"]) == 1 else tuple(act["at"])
                result = live.hold(at, act["value"])
            elif kind == "let_go":
                live.let_go()
            elif kind == "tap":
                at = act["at"][0] if len(act["at"]) == 1 else tuple(act["at"])
                live.tap(at, act["speed"])
            elif kind == "advance":
                result = live.advance(act["duration"])
            elif kind == "drive":
                live.set_drive(Drive(act["amplitude"], act["freq_hz"], tuple(act["at"])))
            elif kind == "setup":
                live.set_setup(act["setup"])
                act = {**act, "setup": plain_setup(act["setup"])}
            elif kind == "until_landed":
                frame = pace(live.setup) / 60
                result = 0
                while not all(w.landed for w in live.windows.values()):
                    live.advance(frame)
                    result += 1
                    assert result < 20000, "no point landed"
            steps.append({"action": act, "result": result, "after": checkpoint(live)})
        return {"inputs": {"setup": plain_setup(setup), "drive": plain_drive(drive)}, "outputs": {"steps": steps}}

    def pluck(at, value):
        return [{"do": "hold", "at": [at], "value": value}, {"do": "let_go"}]

    def advance(d):
        return {"do": "advance", "duration": d}

    h6 = beam.length / 6
    folded = float(dispersion(beam, h6, Scheme.CONSISTENT, np.array([0.5 * math.pi / h6]))[0, 1])
    h40 = string.length / 40
    lower, upper = cb.diatomic_dispersion(string, h40, 3.0, np.array([math.pi / (2 * h40)]))[0]
    rectangle, circle = Plate(0.6, 0.4, 0.003), Plate(0.3, 0.3, 0.003, circular=True)
    base = Setup(string, cb.MeshSpec(20))
    free_left = _medium("String", 1.0, "Free", "Fixed", tension=100.0, line_density=0.01)
    scripts = {
        "a pluck": (
            Setup(string, cb.MeshSpec(10), damping=0.0),
            Drive(),
            [*pluck(0.3, 0.004), advance(0.01), advance(0.02)],
        ),
        "a held point can't be plucked": (
            Setup(string, cb.MeshSpec(10)),
            Drive(),
            [{"do": "hold", "at": [0.0], "value": 0.004}],
        ),
        "a tap": (
            Setup(string, cb.MeshSpec(40), damping=0.0),
            Drive(),
            [{"do": "tap", "at": [0.5], "speed": 0.5}, advance(0.0025)],
        ),
        "live changes": (
            base,
            Drive(),
            [
                *pluck(0.3, 0.004),
                advance(0.003),
                {"do": "setup", "setup": base.with_(medium=string.with_(line_density=0.02))},
                advance(0.002),
                {"do": "setup", "setup": base.with_(medium=string.with_(line_density=0.02, tension=200.0))},
                {"do": "setup", "setup": base.with_(medium=string.with_(line_density=0.02, tension=200.0, length=1.5))},
                {
                    "do": "setup",
                    "setup": base.with_(
                        medium=string.with_(line_density=0.02, tension=200.0, length=1.5),
                        mesh=cb.MeshSpec(10, Scheme.CONSISTENT),
                    ),
                },
                advance(0.002),
                {
                    "do": "setup",
                    "setup": base.with_(
                        medium=string.with_(line_density=0.02, tension=200.0, length=1.5, right=cb.End.FREE),
                        mesh=cb.MeshSpec(10, Scheme.CONSISTENT),
                    ),
                },
                advance(0.002),
                {"do": "setup", "setup": base.with_(damping=0.05)},
                {"do": "setup", "setup": Setup(PRESETS[2].continuum, cb.MeshSpec(8))},
                *pluck(0.7, 0.002),
                advance(0.001),
            ],
        ),
        "a drive changed": (
            base,
            Drive(1e-3, 180.0),
            [
                advance(0.0123),
                {"do": "drive", "amplitude": 1e-3, "freq_hz": 260.0, "at": [0.37, 0.29]},
                advance(0.005),
                *pluck(0.5, 0.003),
                advance(0.002),
            ],
        ),
        "a string lands": (Setup(string, cb.MeshSpec(20), damping=0.03), Drive(1e-3, 180.0), [{"do": "until_landed"}]),
        "past the mesh's band": (
            Setup(string, cb.MeshSpec(20), damping=0.03),
            Drive(1e-3, 700.0),
            [{"do": "until_landed"}],
        ),
        "a matched string lands, then a new mesh": (
            Setup(string, cb.MeshSpec(20, matched=True)),
            Drive(1e-3, 180.0),
            [
                {"do": "until_landed"},
                {"do": "setup", "setup": Setup(string, cb.MeshSpec(10, matched=True))},
                {"do": "until_landed"},
            ],
        ),
        "a beam mesh's second branch": (
            Setup(beam, cb.MeshSpec(6, Scheme.CONSISTENT), damping=0.03),
            Drive(1e-4, folded / cb.TWO_PI),
            [{"do": "until_landed"}],
        ),
        "two masses a cell, in the gap": (
            Setup(string, cb.MeshSpec(40, cell_ratio=3.0), damping=0.03),
            Drive(1e-3, 0.5 * (lower + upper) / cb.TWO_PI),
            [{"do": "until_landed"}],
        ),
        "a joint": (
            Setup(string, cb.MeshSpec(30, joint_at=0.5, joint_ratio=2.0), damping=0.0),
            Drive(),
            [*pluck(0.7, 0.003), advance(0.004), {"do": "tap", "at": [0.25], "speed": 0.3}, advance(0.006)],
        ),
        "a pushed matched string": (
            Setup(free_left, cb.MeshSpec(30, matched=True)),
            Drive(1e-3, 50.0),
            [advance(0.004), advance(0.01)],
        ),
        "a thick beam pushed": (
            Setup(PRESETS[3].continuum, cb.MeshSpec(10), theory=Theory.TIMOSHENKO),
            Drive(1e-5, 900.0),
            [advance(0.0011), {"do": "tap", "at": [0.2], "speed": 0.1}, advance(0.0007)],
        ),
        "a plate": (
            Setup(rectangle),
            Drive(),
            [
                *[{**a, "at": [0.2, 0.1]} if a["do"] == "hold" else a for a in pluck(0, 0.002)],
                {"do": "tap", "at": [0.4, 0.3], "speed": 0.5},
                {"do": "drive", "amplitude": 1e-4, "freq_hz": 30.0, "at": [0.37, 0.29]},
                advance(0.05),
                {"do": "drive", "amplitude": 0.0, "freq_hz": 100.0, "at": [0.37, 0.29]},
                {"do": "setup", "setup": Setup(Plate(0.9, 0.4, 0.003))},
                advance(0.01),
            ],
        ),
        "a circular plate": (
            Setup(circle),
            Drive(),
            [
                {"do": "hold", "at": [0.05, -0.1], "value": 0.001},
                {"do": "let_go"},
                {"do": "tap", "at": [-0.1, 0.0], "speed": 0.3},
                advance(0.004),
                {"do": "setup", "setup": Setup(Plate(0.4, 0.4, 0.003, circular=True))},
                advance(0.004),
                {"do": "setup", "setup": Setup(rectangle)},
            ],
        ),
    }
    cases = {name: play(*script) for name, script in scripts.items()}
    return {"about": "Continuous systems' live run", "cases": plain(cases)}


def continuum_views() -> dict:
    """Continuous systems' views (`view_models/continuum.py`): for each state (the opening, every trial, and a
    beam asked for what it can't take, a matched string, a joint, a bar, free ends, a circular plate), the state
    coerced, its setup's mesh, the texts, the pluck's size and the tap's speed, the error and density views; then the
    run it makes, `FRAMES` frames of the page's pace (a trial that shakes run on until both points land, or `MOST`
    frames), its bodies, a bar's sections, and the dispersion view with and without the theory."""
    from vib_tutorial.course.continuum_trials import TRIALS
    from vib_tutorial.view_models import continuum as view
    from vib_tutorial.view_models.continuum import ContinuumState, Masses, Medium, Start
    from vib_tutorial.view_models.live_continuum import pace

    frames, most = 30, 900
    E = view.End
    states = {
        "opening": ContinuumState("", ""),
        **{f"trial: {t.name}": t for t in TRIALS},
        "a beam asked for too much": ContinuumState(
            "", "", medium=Medium.BEAM, matched=True, joint=True, masses=Masses.TWO, left=E.FIXED, right=E.FREE
        ),
        "a matched string, tapped": ContinuumState("", "", matched=True, start=Start.TAP, elements=30),
        "a joint, plucked": ContinuumState("", "", joint=True, joint_at=0.4, start=Start.PLUCK, elements=20),
        "a bar, plucked": ContinuumState("", "", medium=Medium.BAR, length=1.0, right=E.FREE, start=Start.PLUCK),
        "a free-free beam, mixed": ContinuumState(
            "",
            "",
            medium=Medium.BEAM,
            length=0.3,
            left=E.FREE,
            right=E.FREE,
            masses=Masses.MIXED,
            start=Start.TAP,
            mode=3,
            depth=0.012,
        ),
        "a circular plate, plucked": ContinuumState(
            "", "", medium=Medium.CIRCLE, length=0.3, start=Start.PLUCK, shake=True, freq_hz=150.0
        ),
        "a matched string's density": ContinuumState("", "", matched=True, tab=view.TAB_DENSITY),
    }
    cases: dict[str, Any] = {}
    for name, st in states.items():
        out: dict[str, Any] = {
            "coerced": plain(view.coerced(st)),
            "info": view.info(st),
            "mesh_text": view.mesh_text(st),
            "first_hz": view.first_hz(st),
            "start_size": view.start_size(st),
            "tap_speed": view.tap_speed(st),
            "error": plain(view.error_view(st)),
            "density": plain(view.density_view(st)),
        }
        if not st.plate:
            out["mesh_top_hz"] = view.mesh_top_hz(st)
        run = view.live(st)
        frame = pace(run.setup) / 60
        ran = 0
        while ran < frames or (
            st.shake and not st.plate and ran < most and not all(w.landed for w in run.windows.values())
        ):
            run.advance(frame)
            ran += 1
        out["frames"] = ran
        if st.plate:
            pv = view.plate_view(run)
            out["plate"] = plain(
                dataclasses.replace(pv, u=_round_off(np.nan_to_num(pv.u, nan=0.0).ravel()[::29], 1e-15))
            )
        else:
            bv = view.body_view(run)
            out["body"] = plain(
                dataclasses.replace(
                    bv,
                    x=bv.x[::40],
                    u=_round_off(bv.u[::40], 1e-15),
                    w=_round_off(bv.w, 1e-15),
                    curve_x=bv.curve_x[::40],
                    curve=_round_off(bv.curve[::40], 1e-15),
                    peak=_round_off(bv.peak, 1e-15),
                )
            )
            if bv.axial:
                out["sections"] = plain(view.sections(bv, 50.0))
        out["dispersion"] = plain(view.dispersion_view(st, run, False))
        out["dispersion_theory"] = plain(view.dispersion_view(st, run, True))
        cases[name] = {"inputs": {"state": plain(st)}, "outputs": out}
    return {"about": "Continuous systems' views", "cases": cases}


def continuum_problems() -> dict:
    """Continuous systems' practice problems (`course/continuum_trials.PROBLEMS`)."""
    from vib_tutorial.course.continuum_trials import PROBLEMS
    from vib_tutorial.view_models.continuum import ContinuumState

    return {"about": "Continuous systems' practice problems (course/continuum_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: ContinuumState("", "", **setup))}  # fmt: skip


def frame_problems() -> dict:
    """Frame builder's practice problems (`course/frame_builder_trials.PROBLEMS`)."""
    from vib_tutorial.course.frame_builder_trials import PROBLEMS
    from vib_tutorial.view_models.frame_builder import FrameState

    return {"about": "Frame builder's practice problems (course/frame_builder_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: FrameState("", "", **setup))}  # fmt: skip


def signals() -> dict:
    """Signals & spectra's core (`core/signals.py`): each window's points, its properties at three lengths and its
    spectrum about a line; where tones fold; the samples blocks take; records' averaged spectra (two tones, the same
    with noise, a ringing mode, a tone past Nyquist; each window, block and overlap the cases name), with the line
    each tone reads on; a seismic sensor's two readings and lag; its usable band; mass loading; and the anti-alias
    filter at three rates. A record's samples are kept, so the port analyzes the same numbers."""
    from vib_tutorial.core import signals as sg

    def sample(source, fs, n):
        return sg.sample(source, fs, n)[1]

    windows = {w.name: w for w in sg.WINDOWS}
    records = {
        "two tones": (sg.Source(), 1024.0, 2048),
        "two tones with noise": (sg.Source(noise=0.05), 1024.0, 1024),
        "ringing": (sg.Source(kind=sg.Kind.RINGING, f1=37.3, zeta=0.02), 512.0, 1024),
        "a tone past Nyquist": (sg.Source(f2=700.0, a2=0.5), 1024.0, 1024),
    }
    tones = {
        "two tones": (50.0, 120.0),
        "two tones with noise": (50.0, 120.0),
        "ringing": (37.3,),
        "a tone past Nyquist": (50.0, 700.0),
    }
    analyses = (
        ("two tones", 256, "HANN", 0.0),
        ("two tones", 256, "RECTANGULAR", 0.5),
        ("two tones", 512, "FLAT_TOP", 0.75),
        ("two tones with noise", 128, "HANN", 0.5),
        ("ringing", 1024, "RECTANGULAR", 0.0),
        ("ringing", 256, "FLAT_TOP", 0.5),
        ("a tone past Nyquist", 256, "HANN", 0.5),
    )
    spectra = []
    for name, block, kind, overlap in analyses:
        _, fs, _ = records[name]
        x = sample(*records[name])
        spec = sg.spectrum(x, fs, block, windows[kind], overlap)
        reads = {f: sg.nearest_line_reading(spec, sg.apparent(f, fs)) for f in tones[name]}
        spectra.append(
            {
                "record": name,
                "fs": fs,
                "block": block,
                "window": windows[kind].value,
                "overlap": overlap,
                "freqs": spec.freqs,
                "amplitude": spec.amplitude,
                "psd": spec.psd,
                "blocks": spec.blocks,
                "df": spec.df,
                "reads": [[f, *r] for f, r in reads.items()],
            }
        )

    rs = np.geomspace(0.01, 100.0, 41)
    zetas = (0.0, 0.01, 0.05, 0.3, 0.6, 0.707)
    return plain(
        {
            "about": "Signals & spectra's core (core/signals.py)",
            "windows": {w.value: {str(n): sg.window(w, n) for n in (16, 64, 257)} for w in sg.WINDOWS},
            "props": {w.value: {str(n): asdict(sg.window_props(w, n)) for n in (64, 1024, 4096)} for w in sg.WINDOWS},
            "kernels": {w.value: dict(zip(("bins", "level"), sg.kernel(w, 12.0), strict=True)) for w in sg.WINDOWS},
            "apparent": [
                [f, fs, sg.apparent(f, fs)]
                for f in (0.0, 50.0, 512.0, 700.0, 1100.0, -300.0, 2048.0)
                for fs in (1024.0, 400.0)
            ],
            "blocks_needed": [
                [b, a, o, sg.blocks_needed(b, a, o)] for b in (64, 1024) for a in (1, 4) for o in (0.0, 0.5, 0.75)
            ],
            "records": {name: sample(*r) for name, r in records.items()},
            "spectra": spectra,
            "base_excited": {
                str(z): dict(zip(("r", "acc", "seis", "lag"), (rs, *sg.base_excited(rs, z)), strict=True))
                for z in zetas
            },
            "usable_band": [
                [z, tol, acc, sg.usable_band(z, tol, acc)]
                for z in zetas
                for tol in (0.05, 0.1)
                for acc in (True, False)
            ],
            "mass_loaded": [
                [f, m, ms, sg.mass_loaded(f, m, ms)] for f, m, ms in ((30.0, 1.0, 0.01), (500.0, 0.2, 0.05))
            ],
            "anti_alias": {
                str(fs): dict(zip("Abc", sg.anti_alias(fs, sg.FILTER_POLES, sg.FILTER_RATIO), strict=True))
                for fs in (256.0, 1024.0, 4096.0)
            },
        }
    )


def live_signals() -> dict:
    """Signals & spectra's live run (`view_models/live_signals.py`): scripts of what the reader does (settle the tones,
    hit, change the body, the sensor, the force and the acquisition as it runs, reset) on tones, a hammer by hand and
    triggered, a raw chirp, a tone past Nyquist with the filter off and on, and the force channel; after each the
    clock, the step, the states, the books, the trace's and the samples' length and last row, the analyzer's blocks
    and spectrum, the spectrogram's rows, the block filling, the blows and the tones' truths. Then the body's
    accelerance, a blow's spectrum and the random force's PSD. No noise: the port draws its own (its tests check its
    statistics)."""
    from vib_tutorial.core.signals import Window
    from vib_tutorial.view_models import live_signals as ls

    def acquisition(**kw) -> ls.Acquisition:
        return ls.Acquisition(**{"block": 256, **kw})

    def plain_of(x) -> dict:
        out = {}
        for f in dataclasses.fields(x):
            v = getattr(x, f.name)
            out[f.name] = v.value if isinstance(v, Enum) else v
        return out

    def checkpoint(live: ls.LiveSignals, op: list, n: int | None) -> dict:
        spec = live.spectrum()
        times, _, rows = live.spectrogram()
        ft, fx = live.filling()
        return {
            "op": op,
            "steps": n,
            "t": live.t,
            "K": live.K,
            "h": live.step_size(),
            "x": live.x.copy(),
            "energy": live.energy(),
            "jumps": [[j.t, j.energy, j.cause] for j in live.jumps],
            "trace": live.trace.size,
            "trace_last": live.trace.y[live.trace.size - 1].copy() if live.trace.size else [],
            "samples": live.samples.size,
            "samples_last": live.samples.y[live.samples.size - 1].copy() if live.samples.size else [],
            "blocks": live.blocks,
            "averaged": live.averaged,
            "amplitude": spec.amplitude if spec is not None else None,
            "psd": spec.psd if spec is not None else None,
            "history": times.copy(),
            "history_first": rows[0].copy() if len(rows) else [],
            "filling": [len(ft), ft[-1] if len(ft) else None, fx[-1] if len(fx) else None],
            "next_sample": live.next_sample(),
            "blows": list(live.blows),
            "truth": [[u.hz, u.acceleration, u.force] for u in live.tone_truth()],
        }

    def run(script: list[list], **setup) -> dict:
        live = ls.LiveSignals(**setup)
        out = [checkpoint(live, ["new"], None)]
        for op in script:
            n = None
            match op[0]:
                case "advance":
                    n = live.advance(op[1])
                case "hit":
                    live.hit()
                case "settle":
                    live.settle()
                case "body":
                    live.set_body(ls.Body(*op[1:]))
                case "sensor":
                    live.set_sensor(ls.Sensor(*op[1:]))
                case "excitation":
                    live.set_excitation(replace(live.excitation, **op[1]))
                case "acquisition":
                    live.set_acquisition(replace(live.acquisition, **op[1]))
                case "reset":
                    live.reset()
            out.append(checkpoint(live, op, n))
        return {
            "body": plain_of(setup.get("body", ls.Body())),
            "sensor": plain_of(setup.get("sensor", ls.Sensor())),
            "excitation": plain_of(setup.get("excitation", ls.Excitation())),
            "acquisition": plain_of(setup.get("acquisition", ls.Acquisition())),
            "script": script,
            "steps": out,
        }

    def named(op: list) -> list:
        """An op as the fixture keeps it: a change's enums by their values."""
        if op[0] in ("excitation", "acquisition"):
            return [op[0], {k: v.value if isinstance(v, Enum) else v for k, v in op[1].items()}]
        return op

    scripts = {
        "tones settled": (
            [["settle"], ["advance", 0.3], ["advance", 0.2]],
            {"acquisition": acquisition(averages=2)},
        ),
        "tones, the body and sensor changed": (
            [
                ["settle"],
                ["advance", 0.1],
                ["body", 2.0, 35530.6, 7.54],
                ["advance", 0.1],
                ["sensor", 0.05, 30000.0, 0.01],
                ["advance", 0.1],
                ["excitation", {"f1": 60.0, "force2": 0.3}],
                ["advance", 0.1],
                ["excitation", {"tip": 0.0002}],
                ["advance", 0.05],
            ],
            {"acquisition": acquisition(block=128)},
        ),
        "the hammer by hand": (
            [["hit"], ["advance", 0.25], ["hit"], ["advance", 0.3]],
            {"excitation": ls.Excitation(drive=ls.Drive.NONE), "acquisition": acquisition(block=512, overlap=0.0)},
        ),
        "triggered hits": (
            [["advance", 0.7], ["acquisition", {"averages": 2}], ["advance", 0.3]],
            {
                "excitation": ls.Excitation(drive=ls.Drive.NONE, auto_hit=True, tip=0.002),
                "acquisition": acquisition(averages=4),
            },
        ),
        "a raw chirp": (
            [["advance", 0.6], ["excitation", {"f2": 300.0}], ["advance", 0.3]],
            {
                "excitation": ls.Excitation(drive=ls.Drive.CHIRP, f1=10.0, f2=200.0, sweep=0.5),
                "acquisition": acquisition(fs=512.0, filtered=False, window=Window.FLAT_TOP),
            },
        ),
        "a tone past Nyquist": (
            [
                ["settle"],
                ["advance", 0.5],
                ["acquisition", {"filtered": True}],
                ["advance", 0.3],
                ["acquisition", {"fs": 2048.0}],
                ["advance", 0.3],
                ["acquisition", {"averages": 3}],
                ["advance", 0.3],
                ["acquisition", {"averages": 1}],
                ["reset"],
                ["advance", 0.1],
            ],
            {
                "excitation": ls.Excitation(f2=700.0, force2=0.5),
                "acquisition": acquisition(filtered=False, overlap=0.75),
            },
        ),
        "the force channel": (
            [["settle"], ["advance", 0.4], ["acquisition", {"channel": ls.Channel.ACCELERATION}], ["advance", 0.3]],
            {
                "body": ls.Body.tuned(80.0, 0.05),
                "acquisition": acquisition(block=128, channel=ls.Channel.FORCE, window=Window.RECTANGULAR),
            },
        ),
    }
    runs = {}
    for name, (script, setup) in scripts.items():
        result = run(script, **setup)
        result["script"] = [named(op) for op in script]
        for step in result["steps"]:
            step["op"] = named(step["op"])
        runs[name] = result
    hz = np.geomspace(1.0, 20000.0, 60)
    bodies = {"default": (ls.Body(), ls.Sensor()), "heavy sensor": (ls.Body.tuned(200.0, 0.01, 0.1), ls.Sensor(0.05))}
    return plain(
        {
            "about": "Signals & spectra's live run (view_models/live_signals.py)",
            "runs": runs,
            "hz": hz,
            "accelerances": {k: ls.accelerances(b, s, hz) for k, (b, s) in bodies.items()},
            "accelerance": {
                k: [ls.accelerance(b, s, f) for f in (30.0, 200.0, 1000.0)] for k, (b, s) in bodies.items()
            },
            "blow": {str(tip): ls.blow_spectrum(100.0, tip, hz) for tip in (0.001, 0.0002, 1 / 40.0)},
            "random_psd": ls.random_psd(1.5, hz),
            "steps_a_sample": [
                [e.f1, e.f2, e.tip, a.fs, ls.steps_a_sample(e, a)]
                for e in (ls.Excitation(), ls.Excitation(f2=5000.0), ls.Excitation(tip=0.01))
                for a in (ls.Acquisition(), ls.Acquisition(fs=8192.0), ls.Acquisition(fs=256.0))
            ],
        }
    )


def signals_views() -> dict:
    """Signals & spectra's views (`view_models/signals.py`): for each state (the opening, every trial, and the force
    channel as a PSD, the hammer by hand, a raw chirp close up, a heavy slow sensor, a random force as an amplitude),
    its texts, the Windows and Sensors tabs; then its run at two checkpoints of the page's 60 frames a second (early,
    the first block filling; late, once the spectrogram has two blocks or `MOST` frames ran): the block filling, the
    spectrum, the forces, the readout and the spectrogram; and the opening's run changed as it runs. A long curve
    keeps every kth point (`n` its length). `noisy`: the run draws noise, so a port compares what doesn't depend on
    the draws."""
    from vib_tutorial.core.signals import Window
    from vib_tutorial.course.signals_trials import TRIALS
    from vib_tutorial.view_models import signals as view
    from vib_tutorial.view_models.live_signals import Channel, Drive
    from vib_tutorial.view_models.signals import Scale, SignalsState, Start

    frame, early, most = 1 / 60, 6, 600

    def thin(c) -> dict:
        """Every kth point, those under 1e-9 of the whole curve's largest written as 0: the points kept may miss
        its peaks (a tone's line) and be round-off, which each BLAS rounds its own way."""
        n = len(c.x)
        k = max(1, n // 40)
        y = np.asarray(c.y, dtype=float)
        top = float(np.max(np.abs(y))) if n else 0.0
        return {"n": n, "x": np.asarray(c.x)[::k], "y": _round_off(y[::k], 1e-9 * top)}

    def views(run, st) -> dict:
        tv = view.time_view(run, st)
        sv = view.spectrum_view(run, st)
        fb = view.free_body(run)
        # beside the largest force now, or the drive's size (at a tone's zero every force may be small)
        biggest = max([abs(fb.net.value), *(abs(a.value) for a in fb.arrows), st.force1, st.force2, st.random])
        gv = view.spectrogram_view(run, st)
        image = np.asarray(gv.image)
        kr = max(1, image.shape[0] // 30) if image.size else 1
        kc = max(1, image.shape[1] // 10) if image.size else 1
        return {
            "t": run.t,
            "time": {
                "analog": thin(tv.analog),
                "samples": thin(tv.samples),
                "dots": tv.dots,
                "upper": thin(tv.upper),
                "lower": thin(tv.lower),
                "blows": tv.blows.x,
                "span": tv.span,
                "peak": tv.peak,
                "label": tv.label,
                "units": tv.units,
            },
            "spectrum": {
                "spectrum": thin(sv.spectrum),
                "tones": sv.tones,
                "truth": thin(sv.truth),
                "noise": sv.noise,
                "band": sv.band,
                "nyquist": sv.nyquist,
                # the bottom is the weakest line's (a line at round-off reads its own way) or 10⁻⁷ of the top
                "y_range": (round(sv.y_range[0], 2), sv.y_range[1]),
                "label": sv.label,
                "units": sv.units,
                "note": sv.note,
            },
            "free_body": {
                # an arrow under 1e-9 of the largest is round-off (a tone at its zero, a frame on its period):
                # written as 0, its label left out
                "arrows": [
                    [
                        a.name,
                        a.value if abs(a.value) > 1e-9 * biggest else 0.0,
                        a.role,
                        a.symbol,
                        a.label if abs(a.value) > 1e-6 * biggest else None,
                    ]
                    for a in fb.arrows
                ],
                "net": fb.net.value if abs(fb.net.value) > 1e-9 * biggest else 0.0,
                "scale": fb.scale,
            },
            "readout": view.readout(run, st),
            "spectrogram": {
                "shape": list(image.shape) if image.size else [0, 0],
                "image": image[::kr, ::kc] if image.size else [],
                "rect": gv.rect,
                "nyquist": gv.nyquist,
                "note": gv.note,
            },
        }

    states = {
        "opening": SignalsState("", ""),
        **{f"trial: {t.name}": t for t in TRIALS},
        "the force channel as a PSD": SignalsState(
            "", "", channel=Channel.FORCE, scale=Scale.PSD, block=256, start=Start.SETTLED
        ),
        "the hammer by hand": SignalsState("", "", drive=Drive.NONE, block=512, overlap=0.0, start=Start.RUN),
        "a raw chirp close up": SignalsState(
            "", "", drive=Drive.CHIRP, f1=10.0, f2=300.0, sweep=1.0, filtered=False, zoom=True, block=256,
            window=Window.FLAT_TOP, start=Start.RUN,
        ),
        "a heavy slow sensor": SignalsState(
            "", "", mass=2.0, force2=0.0, sensor_mass=0.1, sensor_hz=5000.0, sensor_zeta=0.3, block=512,
            start=Start.SETTLED,
        ),
        "a random force as an amplitude": SignalsState("", "", drive=Drive.NOISE, block=512, start=Start.RUN),
    }  # fmt: skip
    cases: dict[str, Any] = {}
    for name, st in states.items():
        out: dict[str, Any] = {
            "noisy": st.drive is Drive.NOISE or st.noise > 0,
            "info": view.info(st),
            "acquisition_note": view.acquisition_note(st),
            "natural_hz": [view.natural_hz(st, False), view.natural_hz(st)],
            "zeta": view.zeta(st),
        }
        wv = view.windows_view(st)
        out["windows"] = {"current": wv.current, "note": wv.note, "shapes": [thin(c) for c in wv.shapes]}
        sn = view.sensor_view(st)
        out["sensor"] = {
            "accelerometer": thin(sn.accelerometer),
            "seismometer": thin(sn.seismometer),
            "lag": thin(sn.lag),
            "tones": sn.tones,
            "note": sn.note,
        }
        run = view.live(st)
        hits = (0, 30) if name == "the hammer by hand" else ()
        out["at rest"] = views(run, st)
        ran = 0
        while ran < early:
            if ran in hits:
                run.hit()
            run.advance(frame)
            ran += 1
        out["early"] = views(run, st)
        while ran < most and len(run.history) < 2:
            if ran in hits:
                run.hit()
            run.advance(frame)
            ran += 1
        out["frames"] = ran
        out["late"] = views(run, st)
        if name == "opening":
            moved = replace(st, f1=70.0, mass=1.5, block=512, averages=2)
            view.configure(run, moved)
            for _ in range(40):
                run.advance(frame)
            out["configured"] = {"state": plain(moved), **views(run, moved)}
        cases[name] = {"inputs": {"state": plain(st), "hits": list(hits)}, "outputs": out}
    return plain({"about": "Signals & spectra's views", "frame": frame, "early": early, "most": most, "cases": cases})


def signals_problems() -> dict:
    """Signals & spectra's practice problems (`course/signals_trials.PROBLEMS`)."""
    from vib_tutorial.course.signals_trials import PROBLEMS
    from vib_tutorial.view_models.signals import SignalsState

    return {"about": "Signals & spectra's practice problems (course/signals_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: SignalsState("", "", **setup))}  # fmt: skip


def _medium_plain(c) -> dict:
    return {
        "kind": c.kind.value,
        "length": c.length,
        "left": c.left.value,
        "right": c.right.value,
        "tension": c.tension,
        "line_density": c.line_density,
        "modulus": c.modulus,
        "density": c.density,
        "width": c.width,
        "depth": c.depth,
    }


def _round_off(x, floor: float = 1e-12):
    """Numbers under `floor` written as 0: an undamped scheme's damping ratio and an exact one's period error are
    round-off, which each BLAS rounds its own way."""
    x = np.asarray(x, dtype=float)
    return np.where(np.abs(x) < floor, 0.0, x)


def _tidy_spectral(s) -> dict:
    return {k: float(_round_off(v)) for k, v in asdict(s).items()}


def _integration_scripts() -> dict:
    from vib_tutorial.core.integration import Model

    m = Model()
    return {
        "opening, then Δt doubled and halved": (m, None, [40, ("step", 0.0628), 40, ("step", 0.01), 30]),
        "plucked, heavier, lighter, stiffer, damped": (
            m,
            None,
            [
                ("hold", 0.02),
                ("let_go",),
                30,
                ("model", Model(mass=2.0)),
                30,
                ("model", Model(mass=0.5)),
                30,
                ("model", Model(mass=0.5, stiffness=900.0)),
                30,
                ("model", Model(mass=0.5, stiffness=900.0, damping=2.0)),
                30,
            ],
        ),
        "a stiff mode added and taken away": (
            m,
            0.01,
            [20, ("model", Model(stiff_hz=30.0)), 40, ("model", Model(mass=1.5, stiff_hz=30.0)), 20, ("model", m), 20],
        ),
        "schemes swapped, HHT-α's α changed": (
            m,
            None,
            [20, ("schemes", "HHT", "RK4"), 30, ("alpha", -0.3), 30, ("schemes", "LINEAR", "FOH"), 30],
        ),
        "driven, its frequency changed, then stopped": (
            Model(damping=1.0),
            None,
            [("drive", 5.0, 2.0), 40, ("drive", 5.0, 3.2), 40, ("drive", 0.0, 3.2), 30],
        ),
        "central difference blows up, Euler too, then reset": (
            m,
            0.12,
            [("schemes", "CENTRAL", "EULER"), 60, ("hold", -0.01), 10, ("let_go",), 20, ("reset",), 15],
        ),
    }


def _tidy_measured(m) -> dict | None:
    """A measurement with its round-off (under 1e-9: an exact fit's period error, an undamped one's damping) as 0."""
    return None if m is None else {k: float(_round_off(v, 1e-9)) for k, v in asdict(m).items()}


def _tidy_spectral_view(v):
    """A spectral tab with its curves' and points' round-off as 0, as `_tidy_measured`."""
    return replace(
        v,
        curves=tuple(replace(c, y=_round_off(c.y, 1e-9)) for c in v.curves),
        points=tuple(replace(m, y=_round_off(m.y, 1e-9)) for m in v.points),
    )


def integration_views() -> dict:
    """Numerical integration's views (`view_models/integration.py`): for each state (the opening, each trial's, a
    driven one with the stiff mode, every scheme in turn), its info, step text and limits; `measure` on made-up
    steps (decaying, growing, a real root, too few, blown up, a flat run); and live runs as the page makes them
    (a state's start, frames of 1/60 s each followed by `SpectralRecorder.take`, then Δt changed, a heavier mass, the
    schemes swapped, α, the drive, a pluck, the points cleared): at each checkpoint the body, the trace (every
    `EVERY`th sample of the true motion), the errors, the schemes' rows, why it can't be measured and each spectral
    tab, with and without the theory."""
    from vib_tutorial.core.integration import SCHEMES, Scheme
    from vib_tutorial.course.integration_trials import TRIALS
    from vib_tutorial.view_models import integration as view
    from vib_tutorial.view_models.live_integration import Drive

    def trial(**kw):
        return view.IntegrationTrial("", "", **kw)

    states = {
        "opening": trial(),
        **{f"trial: {t.name}": t for t in TRIALS},
        "driven, a stiff mode, damped": trial(damping=2.0, stiff_hz=200.0, force=3.0, freq_hz=5.0, per_period=20.0),
        **{
            f"schemes: {a.name}, {b.name}": trial(scheme_a=a, scheme_b=b, per_period=6.0)
            for a, b in zip(SCHEMES, SCHEMES[1:] + SCHEMES[:1])
        },
    }
    cases: dict[str, Any] = {}
    for name, st in states.items():
        m = st.model()
        cases[f"state: {name}"] = {
            "inputs": {"state": plain(st)},
            "outputs": plain(
                {
                    "step": st.step(),
                    "zeta": view.zeta(m),
                    "info": view.info(m),
                    "step_text": view.step_text(m, st.step()),
                    "limit_text": view.limit_text(st.schemes),
                }
            ),
        }

    t = np.arange(40)
    made_up = {
        "decaying": (np.exp(-0.02 * t) * np.cos(0.6 * t), 0.6, 0.0, False),
        "damped oscillator": (np.exp(-0.03 * t) * np.cos(0.5 * t + 0.3), 0.5, 0.05, False),
        "growing": (np.exp(0.05 * t) * np.cos(0.9 * t), 0.9, 0.0, False),
        "a real root": (0.9**t, 0.4, 0.0, False),
        "too few": (np.cos(0.6 * t[:8]), 0.6, 0.0, False),
        "blown up, few": (np.cos(2.5 * t[:6]) * 3.0 ** t[:6], 2.5, 0.0, True),
        "flat": (np.full(20, 0.01), 0.6, 0.0, False),
    }
    # measured as written: the fixture keeps 10 figures, and a made-up run's fit can turn on the last of them
    made_up = {k: (np.array(plain(x), dtype=float), o, z, b) for k, (x, o, z, b) in made_up.items()}
    cases["measure"] = {
        "inputs": {k: {"x": x, "omega_h": o, "z": z, "blown": b} for k, (x, o, z, b) in made_up.items()},
        "outputs": plain({k: _tidy_measured(view.measure(x, o, z, b)) for k, (x, o, z, b) in made_up.items()}),
    }

    scripts = {
        "opening: Δt changed, heavier, points cleared": (
            "opening",
            [90, ("per_period", 4.0), 60, ("model", {"mass": 2.0}), 40, ("clear",), 30],
        ),
        "central difference's limit, theory": ("trial: Central difference's limit", [60, ("per_period", 3.2), 60]),
        "RK4's numerical damping, swapped for HHT-α": (
            "trial: RK4's numerical damping",
            [70, ("schemes", "HHT", "AVERAGE"), 50, ("alpha", -0.3), 50],
        ),
        "Explicit Euler grows, blows up": ("trial: Explicit Euler, 50 steps a period", [200]),
        "a stiff mode beside the slow one": ("trial: A stiff mode beside the slow one", [40]),
        "HHT-α with a stiff mode, taken away": (
            "trial: HHT-α damps what it can't resolve",
            [40, ("model", {"stiff_hz": 0.0}), 60],
        ),
        "the exact update under a force, stopped, plucked": (
            "trial: The exact update and a sine force",
            [60, ("drive", 0.0, 2.0), 40, ("hold", 0.015), 5, ("let_go",), 60],
        ),
    }
    for name, (state_name, script) in scripts.items():
        st = states[state_name]
        live = view.live(st)
        recorder = view.SpectralRecorder()
        checkpoints = []

        def snap(live, recorder) -> dict:
            tv = view.time_view(live)
            return plain(
                {
                    "t": live.t,
                    "body": view.body_view(live),
                    "time": {
                        "every": EVERY,
                        "t": tv.t[::EVERY],
                        "x": tv.x[::EVERY],
                        "size": tv.t.size,
                        "dots": tv.dots,
                        "edits": tv.edits,
                        "span": tv.span,
                        "y_range": tv.y_range,
                    },
                    "error": [  # an exact run's errors are round-off: written as 0 under 1e-12 m
                        replace(d, y=_round_off(d.y)) for d in view.error_view(live).curves
                    ],
                    "rows": view.scheme_rows(live),
                    "measurable": view.measurable(live),
                    "points": [
                        {"scheme": p.scheme.name, "ratio": p.ratio, "measured": _tidy_measured(p.measured)}
                        for p in recorder.points
                    ],
                    "spectral": [
                        _tidy_spectral_view(view.spectral_view(tab, live, recorder, theory))
                        for tab in range(3)
                        for theory in (False, True)
                    ],
                }
            )

        for step in script:
            if isinstance(step, int):
                for _ in range(step):
                    live.advance(1 / 60)
                    recorder.take(live)
                checkpoints.append(snap(live, recorder))
            elif step[0] == "per_period":
                live.set_step(view.period(live.model) / step[1])
            elif step[0] == "model":
                live.set_model(replace(live.model, **step[1]))
            elif step[0] == "schemes":
                live.set_schemes((Scheme[step[1]], Scheme[step[2]]))
            elif step[0] == "alpha":
                live.set_alpha(step[1])
            elif step[0] == "drive":
                live.set_drive(Drive(step[1], step[2]))
            elif step[0] == "hold":
                live.hold(step[1])
            elif step[0] == "let_go":
                live.let_go()
            elif step[0] == "clear":
                recorder.clear()
        cases[f"live: {name}"] = {"inputs": {"state": state_name, "script": script}, "outputs": checkpoints}
    return {
        "about": "Numerical integration's views (view_models/integration.py), for native/models' integration_views.",
        "cases": plain(cases),
    }


def integration_problems() -> dict:
    """Numerical integration's practice problems (`course/integration_trials.PROBLEMS`)."""
    from vib_tutorial.course.integration_trials import PROBLEMS
    from vib_tutorial.view_models.integration import IntegrationTrial

    return {"about": "Numerical integration's practice problems (course/integration_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: IntegrationTrial("", "", **setup))}  # fmt: skip


def _frames() -> dict:
    """The Frame builder's frames for the `frame` fixture: the presets in each theory and mass, and frames with
    springs, dampers, torsion, point masses, a mechanism, massless nodes and a damper's massless end."""
    from vib_tutorial.core import frame as fr

    tube = fr.Section(fr.Shape.TUBE, depth=0.06, width=0.06, wall=0.005)
    cant = fr.cantilever(1.0, 4)
    frames: dict[str, Any] = {
        "cantilever": cant,
        "cantilever lumped": replace(cant, lumped=True),
        "cantilever timoshenko": replace(
            fr.cantilever(0.5, 4, fr.Section(depth=0.1, width=0.05)), theory=fr.Theory.TIMOSHENKO
        ),
        "cantilever timoshenko lumped": replace(
            fr.cantilever(0.5, 3, fr.Section(depth=0.1, width=0.05)), theory=fr.Theory.TIMOSHENKO, lumped=True
        ),
        "tube aluminum": fr.cantilever(1.2, 3, tube, fr.ALUMINIUM),
        "simply supported": fr.simply_supported(2.0, 5),
        "portal": fr.portal(2.0, 1.5, 2, girder=fr.Section(depth=0.08, width=0.05)),
        "portal pinned": fr.portal(2.5, 1.2, 1, base=fr.Support.PINNED),
        "warren": fr.warren(4),
        "warren lumped": replace(fr.warren(3, 1.2, 0.9), lumped=True),
        "storeys": fr.storeys(2),
    }
    damped = (
        fr.cantilever(1.0, 3)
        .with_element(fr.Element(fr.Kind.SPRING, 3, None, value=2e4, anchor=(1.0, -0.4)))
        .with_element(fr.Element(fr.Kind.DAMPER, 2, None, value=40.0, anchor=(0.9, -0.5)))
        .with_element(fr.Element(fr.Kind.TORSION_SPRING, 1, None, value=500.0))
        .with_element(fr.Element(fr.Kind.MASS, 3, value=2.0, inertia=0.01))
    )
    frames["damped"] = damped
    frames["damped zeta"] = replace(damped, zeta=0.02)
    frames["proportional zeta"] = replace(fr.portal(2.0, 1.5, 2), zeta=0.03)
    two = fr.simply_supported(2.0, 4).with_element(fr.Element(fr.Kind.DAMPER, 1, 3, value=300.0))
    frames["damper between"] = two.with_element(fr.Element(fr.Kind.TORSION_DAMPER, 2, 4, value=5.0))
    # a four-bar linkage of bars: one mechanism
    frames["mechanism"] = fr.Frame(
        (
            fr.Node(0.0, 0.0, fr.Support.PINNED),
            fr.Node(0.0, 1.0),
            fr.Node(1.0, 1.0),
            fr.Node(1.0, 0.0, fr.Support.PINNED),
        ),
        tuple(fr.Element(fr.Kind.BAR, i, i + 1) for i in range(3)),
    )
    # a mass on a massless node: a spring to ground, a spring and a damper in series through a node with no mass
    frames["massless node"] = fr.Frame(
        (fr.Node(0.0, 0.0, fr.Support.GUIDED_X), fr.Node(1.0, 0.0, fr.Support.GUIDED_X)),
        (
            fr.Element(fr.Kind.MASS, 0, value=1.5),
            fr.Element(fr.Kind.SPRING, 0, None, value=1e4, anchor=(-0.5, 0.0)),
            fr.Element(fr.Kind.SPRING, 0, 1, value=3e3),
            fr.Element(fr.Kind.DAMPER, 1, None, value=20.0, anchor=(1.5, 0.0)),
        ),
    )
    frames["torsion between"] = (
        fr.Frame((fr.Node(0.0, 0.0, fr.Support.PINNED), fr.Node(1.0, 0.0, fr.Support.PINNED)))
        .with_element(fr.Element(fr.Kind.MASS, 0, inertia=0.2))
        .with_element(fr.Element(fr.Kind.MASS, 1, inertia=0.1))
        .with_element(fr.Element(fr.Kind.TORSION_SPRING, 0, 1, value=100.0))
        .with_element(fr.Element(fr.Kind.TORSION_SPRING, 0, None, value=50.0))
    )
    return frames


def frame() -> dict:
    """The Frame builder's model and forced response (`core/frame.py`, `core/frame_response.py`): each frame (its
    plain form) with its matrices' traces, the first element's local matrices, its modes (Hz, the counts, the energy
    shares, the first shapes), the member forces and the first member's curve under mode 1, Rayleigh's α and β, both
    models' modes (ζ, the exact poles, MPC), the real roots and whether it's proportional, the FRF on a sample of the
    grid and the three loads' responses, sampled; the frames that can't be solved, with why; and the editing."""
    from vib_tutorial.core import frame as fr
    from vib_tutorial.core import frame_response as frr

    def c(z) -> dict:
        """A complex series, parts under 1e-9 of its largest |z| written as 0 (an undamped FRF's imaginary part is
        round-off, each BLAS's own)."""
        z = np.asarray(z, dtype=complex)
        floor = 1e-9 * float(np.abs(z).max(initial=0.0))
        return {"re": _round_off(z.real, floor), "im": _round_off(z.imag, floor)}

    cases: dict[str, Any] = {}
    for name, f in _frames().items():
        a = fr.assemble(f)
        out: dict[str, Any] = {"frame": f}
        out["traces"] = [float(np.trace(a.M)), float(np.trace(a.C)), float(np.trace(a.K))]
        out["fixed"], out["unused"] = a.fixed, a.unused
        part = fr.local(f, 0)
        out["local"] = {"dofs": part.dofs, "k": part.k, "m": part.m, "T": part.T, "phi": part.phi}
        m = fr.modes(f, a)
        shown = min(m.hz.size, 6)
        out["hz"] = _round_off(m.hz, 1e-9)
        out["mechanisms"], out["condensed"] = m.mechanisms, m.condensed
        energy = m.energy[:, :shown].copy()
        energy[:, : m.mechanisms] = 0.0  # a mechanism's strain is round-off, its shares round-off over round-off
        out["energy"] = _round_off(energy)
        q = m.shapes[:, m.mechanisms]  # the first elastic mode
        out["shapes"] = _round_off(m.shapes[:, m.mechanisms : m.mechanisms + 3], 1e-9)
        out["forces"] = _round_off(fr.member_forces(a, q * 1e-3), 1e-6)
        members = [k for k, e in enumerate(f.elements) if e.kind.member]
        if members:
            out["curve"] = fr.member_curve(f, members[0], q * 1e-3, 9)
        out["rayleigh"] = frr.rayleigh(f.zeta, m.hz)
        F = frr.formulations(f, a, m)
        out["modes"] = [
            {
                "zeta": _round_off(d.zeta_conventional),
                "hz_exact": d.hz_exact,
                "zeta_exact": _round_off(d.zeta_exact, 1e-6),  # the eigensolver's round-off on a stiff A: ~1e-8
                "mpc": None if d.measures is None else d.measures.mpc,
            }
            for d in F.modes[:shown]
        ]
        out["roots"], out["proportional"] = F.roots, F.proportional
        out["states"] = [F.exact.size, F.conventional.size]
        moving = [i for i in range(f.n_dof) if a.free[i] and not a.massless[i]]
        across = [i for i in moving if i % 3 == 1]  # a v DOF where there's one, coupled to the others
        dof = (across or moving)[0]
        last = [i for i in moving if i % 3 == dof % 3][-1]
        load = frr.Load(node=dof // 3, dof=dof % 3, size=50.0)
        freqs = frr.frf_grid(m.hz)
        out["load"], out["out"] = load, last
        out["grid"] = [freqs.size, freqs[0], freqs[-1], freqs[::97]]
        sample = np.array(plain(freqs[::37]), dtype=float)  # as written: an undamped FRF is steep by its modes
        out["frf"] = {
            "freqs": sample,
            "exact": c(frr.frf(F.exact, sample, dof, last)),
            "conventional": c(frr.frf(F.conventional, sample, dof, last)),
        }
        runs = {}
        for kind in frr.LoadKind:
            ld = replace(load, kind=kind, hz=float(m.hz[m.mechanisms] * 0.8))
            t = frr.record(m.hz, ld)[:601]
            ex, co = frr.response(F.exact, ld, t), frr.response(F.conventional, ld, t)
            runs[kind.name] = {"t": [t[0], t[-1], t.size], "exact": ex[::100, last], "conventional": co[::100, last]}
        out["responses"] = runs
        cases[name] = out
    errors = {}
    loose = fr.Frame((fr.Node(0.0, 0.0, fr.Support.PINNED), fr.Node(1.0, 0.0))).with_element(
        fr.Element(fr.Kind.SPRING, 0, 1, value=10.0)
    )
    # two massless nodes, each sprung to the ground, joined by a damper alone: C over them is singular
    unresisted = fr.Frame(
        (
            fr.Node(0.0, 0.0, fr.Support.GUIDED_X),
            fr.Node(1.0, 0.0, fr.Support.GUIDED_X),
            fr.Node(2.0, 0.0, fr.Support.GUIDED_X),
        )
    )
    for e in (
        fr.Element(fr.Kind.MASS, 0, value=1.0),
        fr.Element(fr.Kind.SPRING, 0, None, value=100.0, anchor=(-1.0, 0.0)),
        fr.Element(fr.Kind.SPRING, 1, None, value=100.0, anchor=(0.0, 0.0)),
        fr.Element(fr.Kind.SPRING, 2, None, value=100.0, anchor=(3.0, 0.0)),
        fr.Element(fr.Kind.DAMPER, 1, 2, value=5.0),
    ):
        unresisted = unresisted.with_element(e)
    for name, f in {
        "no free": fr.Frame((fr.Node(0.0, 0.0, fr.Support.CLAMPED),)),
        "no mass": loose,
        "loose": fr.Frame((fr.Node(0.0, 0.0, fr.Support.PINNED), fr.Node(1.0, 0.0), fr.Node(2.0, 0.0)))
        .with_element(fr.Element(fr.Kind.MASS, 1, value=1.0))
        .with_element(fr.Element(fr.Kind.SPRING, 0, 1, value=10.0))
        .with_element(fr.Element(fr.Kind.SPRING, 1, 2, value=10.0))
        .with_element(fr.Element(fr.Kind.TORSION_DAMPER, 2, None, value=1.0)),
        "unresisted": unresisted,
    }.items():
        try:
            frr.formulations(f)
            errors[name] = {"frame": f, "error": None}
        except fr.FrameError as e:
            errors[name] = {"frame": f, "error": str(e)}
    p = fr.portal(2.0, 1.5, 1)
    editing = {
        "frame": p,
        "divided": p.divide(1, 3),
        "without node": p.divide(1, 3).without_node(4),
        "node at": [p.node_at(2.0, 1.5), p.node_at(1.0, 1.0)],
        "extent": fr.storeys(2).extent(),
        "labels": [fr.dof_label(d) for d in (0, 4, 8, 11)],
    }
    return {"about": frame.__doc__, "cases": plain({"frames": cases, "errors": errors, "editing": editing})}


def live_frame() -> dict:
    """The Frame builder's live run (`view_models/live_frame.py`): scripts of what the reader does (tap, hold and
    let go, drive, start from a mode, edit as it runs, a layout change, reset) on the `frame` fixture's frames and a
    frame that can't run, and after each the clock, the drive's phase, the samples stepped, every DOF's displacement,
    the energies, the reactions, the members' forces, the books, the record's length and last row."""
    from vib_tutorial.core import frame as fr
    from vib_tutorial.view_models import live_frame as lf

    frames = _frames()

    def checkpoint(live: lf.LiveFrame, op: list, n: int | None) -> dict:
        members = [k for k, e in enumerate(live.frame.elements) if e.kind.member]
        last = live.records.y[live.records.size - 1] if live.records.size else []
        return {
            "op": op,
            "error": live.error,
            "t": live.t,
            "theta": live.theta,
            "samples": n,
            "q": _round_off(live.displacements(), 1e-15),
            "energies": live.energies(),
            "reactions": _round_off(live.reactions(), 1e-9),
            "forces": _round_off(live.member_forces()[members], 1e-6) if members else [],
            "jumps": [[j.t, j.energy, j.cause] for j in live.jumps],
            "records": live.records.size,
            "last": _round_off(last, 1e-15),
            "held": live.held is not None,
            "step": live.step_size() if live.result is not None else None,
            "pace": live.pace(),
        }

    def run(frame: fr.Frame, script: list[list], drive: lf.Drive | None = None) -> dict:
        live = lf.LiveFrame(frame, drive)
        out = [checkpoint(live, ["new"], None)]
        for op in script:
            n = None
            match op[0]:
                case "advance":
                    n = live.advance(op[1])
                case "tap":
                    live.tap(op[1], (op[2], op[3]))
                case "hold":
                    n = int(live.hold(op[1], (op[2], op[3])))
                case "let go":
                    live.let_go()
                case "drive":
                    live.set_drive(lf.Drive(op[1], op[2], op[3], op[4]))
                case "frame":
                    n = int(live.set_frame(op[1]))
                case "mode":
                    assert live.result is not None
                    live.start(live.result.shapes[:, op[1]] * op[2])
                case "reset":
                    live.reset()
            out.append(checkpoint(live, op, n))
        return {"frame": frame, "drive": drive, "steps": out}

    cant = frames["cantilever"]
    portal = frames["proportional zeta"]
    f1 = float(fr.modes(portal).hz[0])
    damped = frames["damped"]
    deeper = replace(
        portal,
        elements=tuple(
            replace(e, section=fr.Section(depth=0.07, width=0.05)) if e.kind.member else e for e in portal.elements
        ),
    )
    scripts = {
        "cantilever tapped then plucked": (
            cant,
            [
                ["tap", 4, 0.0, 2.0],
                ["advance", 0.05],
                ["advance", 0.1],
                ["hold", 2, 0.0, 0.002],
                ["advance", 0.1],
                ["let go"],
                ["advance", 0.05],
            ],
        ),
        "portal driven and edited": (
            portal,
            [
                ["drive", 2, 1, 50.0, 0.9 * f1],
                ["advance", 0.5],
                ["advance", 1.0],
                ["drive", 2, 1, 50.0, 1.1 * f1],
                ["advance", 0.4],
                ["frame", replace(portal, zeta=0.05)],
                ["advance", 0.3],
                ["frame", deeper],
                ["advance", 0.3],
                ["frame", deeper.with_node(3.0, 0.0, fr.Support.PINNED)],
                ["advance", 0.1],
            ],
        ),
        "warren plucked and tapped": (
            frames["warren"],
            [["hold", 6, 0.001, -0.003], ["let go"], ["advance", 0.02], ["tap", 2, 1.0, -3.0], ["advance", 0.03]],
        ),
        "damped, its mass halved": (
            damped,
            [
                ["tap", 3, 0.0, 1.0],
                ["advance", 0.1],
                ["frame", damped.replace_element(len(damped.elements) - 1, replace(damped.elements[-1], value=1.0))],
                ["advance", 0.1],
            ],
        ),
        "massless node": (
            frames["massless node"],
            [["tap", 0, 0.5, 0.0], ["advance", 0.3], ["hold", 1, 0.01, 0.0], ["let go"], ["advance", 0.2]],
        ),
        "mechanism held": (frames["mechanism"], [["hold", 1, 0.002, 0.001], ["let go"], ["advance", 0.01]]),
        "a mode, then reset": (
            frames["storeys"],
            [["mode", 1, 0.01], ["advance", 0.5], ["reset"], ["tap", 4, 3.0, 0.0], ["advance", 0.2]],
        ),
        "a drive on a fixed DOF": (cant, [["drive", 0, 1, 10.0, 30.0], ["advance", 0.1]]),
        "edited while held": (
            cant,
            [["hold", 4, 0.0, 0.003], ["frame", replace(cant, zeta=0.03)], ["let go"], ["advance", 0.05]],
        ),
        "torsion between": (frames["torsion between"], [["tap", 0, 0.0, 0.0], ["mode", 1, 0.1], ["advance", 0.4]]),
        "can't run": (
            fr.Frame((fr.Node(0.0, 0.0, fr.Support.PINNED), fr.Node(1.0, 0.0))).with_element(
                fr.Element(fr.Kind.SPRING, 0, 1, value=10.0)
            ),
            [["advance", 0.1], ["tap", 1, 1.0, 0.0], ["hold", 1, 0.01, 0.0], ["let go"]],
        ),
    }
    cases = {name: run(f, script) for name, (f, script) in scripts.items()}
    cases["driven from the start"] = run(portal, [["advance", 0.6]], lf.Drive(4, 0, 20.0, 1.3 * f1))
    return {"about": live_frame.__doc__, "cases": plain(cases)}


def frame_views() -> dict:
    """The Frame builder's panels (`view_models/frame_builder.py`): for each trial and the states that reach each
    branch (each matrix, an element of each kind picked, a node, the free DOFs only, a shaker on a held DOF or a
    turn, a frame that can't run, nothing built), the summary, the modes' table, the shaker's DOF, the plotted DOF,
    the trace's span, the start, the Assembly tab's blocks and the Formulations tab; the Response tab after a short
    run; and the canvas through scripts (a start, a run, a tap of `tap_impulse`'s size, a hold, a color change), its
    `Display` carried along."""
    from vib_tutorial.core import frame as fr
    from vib_tutorial.course import frame_builder_trials as ft
    from vib_tutorial.view_models import frame_builder as fb

    def blocks(view) -> list:
        return [
            {
                "text": b.text,
                "matrix": None
                if b.matrix is None
                else _round_off(b.matrix, 1e-12 * max(1.0, float(np.abs(b.matrix).max(initial=0.0)))),
                "rows": list(b.rows),
                "cols": list(b.cols),
                "title": b.title,
                "tint": None if b.tint is None else b.tint,
                "struck_rows": None if b.struck_rows is None else b.struck_rows,
                "struck_cols": None if b.struck_cols is None else b.struck_cols,
            }
            for b in view.blocks
        ]

    def c(z) -> dict:
        z = np.asarray(z, dtype=complex)
        floor = 1e-9 * float(np.abs(z).max(initial=0.0))
        return {"re": _round_off(z.real, floor), "im": _round_off(z.imag, floor)}

    def panels(state: fb.FrameState, node: int | None = None) -> dict:
        s = fb.solved(state.frame)
        start = fb.mode_start(state)
        forms = fb.formulations_view(state)
        run = fb.live(state)
        run.advance(min(0.05, 6 * fb.trace_span(state, s.result) / fb.TRACE_PERIODS))
        r = fb.response_view(state, run)
        return {
            "state": state,
            "node": node,
            "summary": fb.summary(state),
            "rows": [list(row) for row in fb.mode_rows(state)],
            "default_drive": list(fb.default_drive(state.frame)),
            "drive_at": list(fb.drive_at(state)),
            "out_at": fb.out_at(state),
            "drive": fb.drive(state),
            "span": fb.trace_span(state, s.result),
            "start": None if start is None else [_round_off(start[0], 1e-15), _round_off(start[1], 1e-12)],
            "assembly": {"note": (av := fb.assembly_view(state, node)).note, "blocks": blocks(av)},
            "formulations": {
                "rows": [list(row) for row in forms.rows],
                "note": forms.note,
                "x": _round_off(forms.x, 1e-9),
                "y": _round_off(forms.y, 1e-9),
                "shape_note": forms.shape_note,
            },
            "response": {
                "freqs": r.freqs[::37],
                "exact": c(r.exact[::37]),
                "conventional": c(r.conventional[::37]),
                "points": r.freqs.size,
                "label": r.magnitude_label,
                "note": r.note,
                "t": r.t[::50],
                "y": _round_off(r.y[::50], 1e-15),
                "samples": r.t.size,
                "trace_label": r.trace_label,
                "trace_unit": r.trace_unit,
            },
        }

    trials = {t.name: t for t in ft.TRIALS}
    cant = trials["A cantilever in four beams"]
    tuned = trials["A tuned mass damper"]
    timo = fb.FrameState("", "", frame=replace(fr.cantilever(1.0, 2), theory=fr.Theory.TIMOSHENKO), picked=1)
    torsion = fb.FrameState(
        "",
        "",
        frame=fr.cantilever(1.0, 2)
        .with_element(fr.Element(fr.Kind.TORSION_SPRING, 2, None, value=500.0))
        .with_element(fr.Element(fr.Kind.TORSION_DAMPER, 1, None, value=2.0)),
        picked=4,
        matrix=fb.Matrix.C,
    )
    states = {
        **{name: (t, None) for name, t in trials.items()},
        "stiffness, a node": (cant.with_(picked=None), 2),
        "mass, the tip mass picked": (tuned.with_(picked=7, matrix=fb.Matrix.M), None),
        "damping, the damper picked": (tuned.with_(picked=6, matrix=fb.Matrix.C), None),
        "the spring picked, free DOFs only": (tuned.with_(picked=5, free_only=True), None),
        "a Timoshenko beam picked": (timo, None),
        "a torsion damper picked": (torsion, None),
        "a bar at an angle picked": (trials["A Warren truss: bars only"].with_(picked=4), None),
        "the shaker on a clamped node": (cant.with_(shake=True, drive_node=0), None),
        "a turn plotted, a moment shaking": (cant.with_(shake=True, drive_node=4, drive_dof=2, out=14), None),
        "a node gone": (cant.with_(drive_node=9, out=40), None),
        "in a damped mode": (trials["A damper in the first story"].with_(mode=1), None),
        "a mode past the last": (cant.with_(mode=40), None),
        "can't run": (
            fb.FrameState(
                "",
                "",
                frame=fr.Frame((fr.Node(0.0, 0.0, fr.Support.PINNED), fr.Node(1.0, 0.0))).with_element(
                    fr.Element(fr.Kind.SPRING, 0, 1, value=10.0)
                ),
            ),
            1,
        ),
        "nothing built": (fb.FrameState("", ""), None),
        "a massless damped node": (
            fb.FrameState("", "", frame=_frames()["massless node"], start=fb.Start.DAMPED),
            None,
        ),
    }
    cases: dict[str, Any] = {name: panels(state, node) for name, (state, node) in states.items()}

    def canvas(state: fb.FrameState, script: list) -> dict:
        first = state
        run = fb.live(state)
        display = fb.Display()
        out = []
        for op in script:
            if op[0] == "advance":
                run.advance(op[1])
            elif op[0] == "tap":
                impulse = fb.tap_impulse(run, op[1])
                run.tap(op[1], impulse)
                display.reset()
            elif op[0] == "hold":
                run.hold(op[1], (op[2], op[3]))
                display.reset()
            elif op[0] == "let go":
                run.let_go()
                display.reset()
            elif op[0] == "color":
                state = state.with_(color=fb.Color[op[1]])
            v = fb.canvas_view(state, run, display)
            out.append(
                {
                    "op": op,
                    "impulse": list(impulse) if op[0] == "tap" else None,
                    "q": _round_off(v.q, 1e-12),
                    "gain": v.gain,
                    "strokes": [{"role": k.role, "level": k.level, "x": k.x, "y": k.y} for k in v.strokes],
                    "reactions": [[r.node, r.fx, r.fy, r.moment] for r in v.reactions],
                    "text": v.text,
                    "reach": display.reach,
                    "top": {k: float(_round_off(v, 1e-6)) for k, v in display.top.items()},  # round-off: 0
                }
            )
        return {"state": first, "steps": out}

    run_script = [
        ["start"],
        ["advance", 0.01],
        ["tap", 2],
        ["advance", 0.004],
        ["color", "AXIAL"],
        ["hold", 3, 0.0, 0.004],
        ["color", "PLAIN"],
        ["let go"],
        ["advance", 0.003],
    ]
    canvases = {
        # a horizontal cantilever's members carry no axial force: its shading by it would be round-off
        "a cantilever": canvas(cant, [op for op in run_script if op != ["color", "AXIAL"]]),
        "a portal": canvas(trials["A portal frame: sway"], run_script),
        "a truss": canvas(
            trials["A Warren truss: bars only"],
            [["start"], ["advance", 0.002], ["tap", 6], ["advance", 0.002], ["color", "BENDING"]],
        ),
        "a square of bars": canvas(trials["A square of bars"], [["start"], ["tap", 2], ["advance", 0.05]]),
        "shaken": canvas(
            trials["Resonance from rest"], [["start"], ["advance", 0.2], ["color", "AXIAL"], ["advance", 0.05]]
        ),
        "a tip on a guide": canvas(tuned, [["start"], ["tap", 5], ["advance", 0.03], ["hold", 4, 0.0, -0.002]]),
        "can't run": canvas(states["can't run"][0], [["start"], ["tap", 1], ["advance", 0.1]]),
    }
    return {"about": frame_views.__doc__, "cases": plain(cases), "canvases": plain(canvases)}


def noise() -> dict:
    """`core/noise.py`'s filters and driven chain: Butterworth bands as states (scipy's realization) and their power
    gains, the knots' PSD, and the chain driven by streams onto a mass or the base, through a filter or straight in,
    with other forces. (The knots' draws are NumPy's: a port checks their statistics, not these.)"""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core import noise as nz

    f = np.geomspace(0.05, 500.0, 60)
    bands = {}
    for name, (order, hi, lo) in {
        "a live band": (8, 40.0, 0.5),
        "a low-pass": (8, 40.0, 0.0),
        "a gentle band": (2, 10.0, 1.0),
        "one pole": (1, 5.0, 0.0),
    }.items():
        b = nz.butterworth(order, hi, lo)
        bands[name] = {"order": order, "f_hi": hi, "f_lo": lo, "A": b.A, "b": b.b, "c": b.c, "gain": b.gain(f)}
    chain = ChainSystem(np.array([1.0, 2.0, 0.5]), np.array([500.0, 300.0, 800.0]), np.array([0.5, 8.0, 0.2]))
    shaping = nz.butterworth(2, 10.0, 1.0)
    driven = {}
    for name, (targets, shaped, forces, base) in {
        "the base, filtered": ([nz.BASE], True, [], False),
        "two masses, straight in, a force": ([0, 2], False, [1], False),
        "a mass filtered, the base kept": ([1], True, [], True),
    }.items():
        d = nz.driven_chain(chain, targets, shaping if shaped else None, forces, base)
        driven[name] = {
            "targets": targets,
            "shaped": shaped,
            "forces": forces,
            "base": base,
            "A": d.A,
            "B": d.B,
            "filters": d.filters,
            "is_base": d.base,
            "rows": d.stream_rows,
        }
    return plain(
        {
            "f": f,
            "bands": bands,
            "knot_psd": {"rms": 0.7, "spacing": 0.01, "psd": nz.knot_psd(f, 0.7, 0.01)},
            "chain": {"masses": chain.masses, "stiffness": chain.stiffness, "damping": chain.damping},
            "shaping": {"order": 2, "f_hi": 10.0, "f_lo": 1.0},
            "driven": driven,
        }
    )


def random_vibration() -> dict:
    """`core/random_vibration.py`: for each case (a chain, an input, an output) the input's PSD, reach and RMS, the
    transfer at a few lines, the exact response PSD on its grid (every kth point), its RMS, Miles' estimate mode by
    mode, Rice's rates, the statistical bandwidth and the RMS's scatter, the peak factors and the settling time; and
    Davenport, Vanmarcke, the Gaussian exceedances and Rice's peak distribution alone."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core import random_vibration as rv
    from vib_tutorial.core.measurement import settle_time
    from vib_tutorial.core.modal import modal_analysis

    graded = ChainSystem(np.array([1.0, 2.0, 0.5]), np.array([500.0, 300.0, 800.0]), np.array([0.5, 8.0, 0.2]))
    uniform = ChainSystem.uniform(4)
    chains = {"graded": graded, "uniform": uniform}
    live = 1 / (32 * 40.0)
    cases = {
        "a flat base, absolute acceleration": ("uniform", rv.RandomInput(), rv.Output()),
        "a live base band": (
            "uniform",
            rv.RandomInput(rv.Input.BASE, 0.02, 0.5, 40.0, edges=8, step=live),
            rv.Output(rv.Quantity.ACCELERATION, 3),
        ),
        "a force on one mass, a displacement": (
            "graded",
            rv.RandomInput(rv.Input.FORCE_ONE, 1.0, 2.0, 50.0, mass=1),
            rv.Output(rv.Quantity.DISPLACEMENT, 2),
        ),
        "forces on every mass, a spring, live": (
            "graded",
            rv.RandomInput(rv.Input.FORCE_ALL, 0.5, 0.0, 40.0, edges=8, step=live),
            rv.Output(rv.Quantity.SPRING, 1),
        ),
        "a base under a spring force": (
            "graded",
            rv.RandomInput(rv.Input.BASE, 0.01, 1.0, 30.0),
            rv.Output(rv.Quantity.SPRING, 0),
        ),
    }
    lines = np.array([0.3, 1.0, 3.7, 9.0, 22.0, 39.5, 55.0])
    out_cases = {}
    for name, (chain_name, inp, out) in cases.items():
        system = chains[chain_name]
        result = modal_analysis(rv.linear(system))
        p = rv.predict(system, inp, out, result)
        r = rv.rice(p)
        k = max(1, p.f.size // 60)
        out_cases[name] = {
            "chain": chain_name,
            "input": {
                "kind": inp.kind.name,
                "level": inp.level,
                "f_lo": inp.f_lo,
                "f_hi": inp.f_hi,
                "mass": inp.mass,
                "edges": inp.edges,
                "step": inp.step,
            },
            "output": {"quantity": out.quantity.name, "index": out.index},
            "si_level": inp.si_level,
            "rms_in": inp.rms,
            "reach": inp.reach,
            "psd_in": inp.psd(lines),
            "transfer": _complex(rv.transfer(system, inp, out, lines)),
            "grid": {"n": p.f.size, "first": p.f[0], "last": p.f[-1], "f": p.f[::k], "psd": p.psd[::k]},
            "rms": p.rms,
            "cumulative": p.cumulative[::k],
            "miles": [list(m) for m in p.miles],
            "miles_rms": p.miles_rms,
            "rice": {"sigma": r.sigma, "nu0": r.nu0, "nu_peak": r.nu_peak, "delta": r.delta, "alpha": r.alpha},
            "moments": rv.spectral_moments(p.f, p.psd),
            "bandwidth": rv.statistical_bandwidth(p),
            "scatter": rv.rms_scatter(p, 10.0),
            "peak_factors": [r.peak_factor(60.0), r.clumped_peak_factor(60.0)],
            "settle": settle_time(result),
            "narrowest": rv.narrowest(inp, result),
        }
    eta = np.linspace(-3.0, 5.0, 33)
    return plain(
        {
            "chains": {
                n: {"masses": c.masses, "stiffness": c.stiffness, "damping": c.damping} for n, c in chains.items()
            },
            "lines": lines,
            "cases": out_cases,
            "davenport": [[c, rv.davenport(c)] for c in (0.5, 1.0, 10.0, 300.0, 1e6)],
            "vanmarcke": [[c, d, rv.vanmarcke(c, d)] for c, d in ((0.5, 0.3), (50.0, 0.1), (300.0, 0.3), (1e5, 0.9))],
            "exceedance": [rv.gaussian_exceedance(x) for x in (0.5, 1.0, 2.0, 3.0, 4.5)],
            "eta": eta,
            "peak_pdf": {str(a): rv.peak_pdf(eta, a) for a in (1.0, 0.95, 0.7, 0.2, 0.0)},
        }
    )


def live_random() -> dict:
    """Random vibration's live run (`view_models/live_random.py`), its knots silenced (`knots.rms` 0) from a state set
    by hand, so the port matches it step by step (its own knots it checks by their statistics): scripts of what the
    reader does (run on, change the output, the block, the stretch, the masses, a spring, the input's kind and band,
    settle, another number of masses); after each the clock, the step, the states, the books, the trace, the
    analyzer, the statistics, the running RMS, the prediction and Rice's rates, and what acts now."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core import random_vibration as rv
    from vib_tutorial.view_models import live_random as lr

    def plain_input(inp: rv.RandomInput) -> dict:
        return {
            "kind": inp.kind.name,
            "level": inp.level,
            "f_lo": inp.f_lo,
            "f_hi": inp.f_hi,
            "mass": inp.mass,
        }

    def plain_chain(c: ChainSystem) -> dict:
        return {"masses": c.masses, "stiffness": c.stiffness, "damping": c.damping}

    def checkpoint(live: lr.LiveRandom, op: list, n: int | None) -> dict:
        spec = live.spectrum()
        st = live.statistics()
        forces, base = live.acting()
        size = live.trace.size
        return {
            "op": op,
            "steps": n,
            "t": live.t,
            "h": live.step_size(),
            "dropped": live.dropped,
            "started": live.started,
            "x": live.x.copy(),
            "energy": live.energy(),
            "jumps": [[j.t, j.energy, j.cause] for j in live.jumps],
            "trace": size,
            "trace_last": live.trace.y[size - 1].copy() if size else [],
            "block": live.block,
            "fs": live.fs,
            "blocks": live.blocks,
            "filled": live.filled(),
            "psd": spec.psd if spec is not None else None,
            "rms": live.rms(),
            "rms_history": [len(live.rms_history), list(live.rms_history[-1]) if live.rms_history else None],
            "statistics": {
                "duration": st.duration,
                "steps": st.steps,
                "rms": st.rms,
                "skewness": st.skewness,
                "kurtosis": st.kurtosis,
                "exceedance": list(st.exceedance),
                "density": st.density,
                "nu0": st.nu0,
                "nu_peak": st.nu_peak,
                "peak_density": st.peak_density,
                "peaks": st.peaks,
                "maxima": st.maxima,
            },
            "prediction": [live.prediction.rms, live.prediction.miles_rms],
            "rice": [live.rice.sigma, live.rice.nu0, live.rice.nu_peak, live.rice.delta],
            "acting": [forces, base],
        }

    def run(chain: ChainSystem, x0: list[float], script: list[list], **setup) -> dict:
        live = lr.LiveRandom(chain, **setup)
        live.x[: len(x0)] = x0
        live.knots.rms = 0.0
        start = plain_input(live.input)
        out = [checkpoint(live, ["new"], None)]
        for op in script:
            n = None
            match op[0]:
                case "advance":
                    n = live.advance(op[1], *op[2:])
                case "output":
                    live.set_output(rv.Output(rv.Quantity[op[1]], op[2]))
                case "block":
                    live.set_block(op[1])
                case "stretch":
                    live.set_stretch(op[1])
                case "chain":
                    live.set_system(ChainSystem(np.array(op[1]), np.array(op[2]), np.array(op[3])))
                case "input":
                    live.set_input(rv.RandomInput(rv.Input[op[1]], *op[2:]))
                case "settle":
                    live.settle()
                case "kick":
                    live.x[: len(op[1])] = op[1]
            live.knots.rms = 0.0  # a reset or a new input draws again: silenced
            out.append(checkpoint(live, op, n))
        return {
            "chain": plain_chain(chain),
            "x0": x0,
            "setup": setup | {"input": start},
            "checkpoints": out,
        }

    graded = ChainSystem(np.array([1.0, 2.0, 0.5]), np.array([500.0, 300.0, 800.0]), np.array([0.5, 8.0, 0.2]))
    scripts = {
        "the base, every change": run(
            graded,
            [0.01, -0.02, 0.015, 0.1, 0.0, -0.2],
            [
                ["advance", 0.37],
                ["advance", 1.0],
                ["output", "SPRING", 1],
                ["advance", 2.0],
                ["block", 128],
                ["advance", 5.0],
                ["advance", 1.0, 100],
                ["chain", [1.0, 3.0, 0.5], [500.0, 300.0, 800.0], [0.5, 8.0, 0.2]],
                ["advance", 0.5],
                ["chain", [1.0, 3.0, 0.5], [500.0, 450.0, 800.0], [0.5, 8.0, 0.2]],
                ["advance", 0.5],
                ["stretch", 0.3],
                ["advance", 3.0],
                ["input", "FORCE_ONE", 1.0, 0.0, 20.0, 2],
                ["advance", 1.0],
                ["input", "FORCE_ALL", 0.5, 1.0, 15.0],
                ["advance", 1.0],
                ["output", "DISPLACEMENT", 0],
                ["advance", 2.0],
                ["settle"],
                ["advance", 0.5],
                ["input", "BASE", 0.02, 0.5, 10.0],
                ["advance", 1.0],
            ],
            block=256,
            stretch=1.0,
        ),
        "the default, then fewer masses": run(
            ChainSystem.uniform(4),
            [0.02, 0.0, -0.01, 0.0],
            [
                ["advance", 3.0],
                ["output", "ACCELERATION", 1],
                ["advance", 0.4],
                ["chain", [1.0, 1.0, 1.0], [1000.0, 1000.0, 1000.0], [1.0, 1.0, 1.0]],
                ["kick", [0.0, 0.01, 0.0, 0.0, 0.0, 0.3]],
                ["advance", 0.2],
            ],
        ),
    }
    return plain({"scripts": scripts})


def random_views() -> dict:
    """Random vibration's views (`view_models/random_vibration.py`): for each state (the opening, every trial, a force
    on m2 read at spring 3, a chain of its own, a ten-second stretch) on the default chain, what `resolve` leaves it,
    then its run at two checkpoints of the page's 60 frames a second at the state's speed (early, 6 frames; late,
    240), the knots silenced from a state set by hand (the port's knots are its own): the info, the analyzer's note,
    the drawn chain, the time trace, the running RMS, the PSD and the input's, the statistics, Miles' table and the
    readout; and the opening's run changed to a trial as it runs. A long curve keeps every kth point."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core.random_vibration import Input, Quantity
    from vib_tutorial.course.random_trials import TRIALS
    from vib_tutorial.view_models import random_vibration as view
    from vib_tutorial.view_models.random_vibration import RandomState

    frame, early, late = 1 / 60, 6, 240

    def thin(c) -> dict:
        n = len(c.x)
        k = max(1, n // 40)
        y = np.asarray(c.y, dtype=float)
        top = float(np.max(np.abs(y))) if n else 0.0
        return {"n": n, "x": np.asarray(c.x)[::k], "y": _round_off(y[::k], 1e-9 * top)}

    def views(run) -> dict:
        cv = view.chain_view(run)
        tv = view.time_view(run)
        rv = view.rms_view(run)
        pv = view.psd_view(run)
        iv = view.input_view(run)
        sv = view.statistics_view(run)
        mv = view.miles_view(run)
        return {
            "t": run.t,
            "info": view.info(run),
            "analyzer_note": view.analyzer_note(run),
            "chain": {
                "x": cv.x,
                "ground": cv.ground,
                "peak": cv.peak,
                "force": cv.force,
                "target": cv.target,
                "force_scale": cv.force_scale,
            },
            "time": {
                "response": thin(tv.response),
                "sigma": tv.sigma,
                "span": tv.span,
                "marks": tv.marks,
                "label": tv.label,
                "units": tv.units,
            },
            "rms": {
                "run": thin(rv.run),
                "exact": rv.exact,
                "upper": thin(rv.upper),
                "lower": thin(rv.lower),
                "span": rv.span,
            },
            "psd": {
                "estimate": thin(pv.estimate),
                "exact": thin(pv.exact),
                "modes": pv.modes,
                "cumulative_exact": thin(pv.cumulative_exact),
                "cumulative_estimate": thin(pv.cumulative_estimate),
                "miles": pv.miles,
                "run": pv.run,
                "x_range": pv.x_range,
                "units": pv.units,
                "note": pv.note,
            },
            "input": {"psd": thin(iv.psd), "band": iv.band, "units": iv.units},
            "statistics": {
                "histogram": thin(sv.histogram),
                "gaussian": thin(sv.gaussian),
                "peaks": thin(sv.peaks),
                "rice": thin(sv.rice),
                "alpha": sv.alpha,
                "rows": [list(r) for r in sv.rows],
                "largest": sv.largest,
            },
            "miles": {"rows": [list(r) for r in mv.rows], "note": mv.note},
            "readout": view.readout(run),
        }

    def quiet_run(st: RandomState):
        run = view.live(replace(st, settled=False))
        run.knots.rms = 0.0
        n = run.n
        run.x[:n] = [0.01 * (i + 1) * (-1) ** i for i in range(n)]
        run.x[n : 2 * n] = [0.05 * (-1) ** i for i in range(n)]
        return run

    def frames(run, count: int, speed: float) -> None:
        for _ in range(count):
            run.advance(frame * speed)

    chain = ChainSystem.uniform(4)
    states = {
        "opening": RandomState("", ""),
        **{f"trial: {t.name}": replace(t, predict=None) for t in TRIALS},
        "a force on m2, spring 3": RandomState("", "", kind=Input.FORCE_ONE, mass=1, quantity=Quantity.SPRING, index=2),
        "a chain of its own": RandomState(
            "", "", masses=(1.0, 2.0, 0.5), springs=(500.0, 300.0, 800.0), dampers=(0.5, 8.0, 0.2), level=0.02
        ),
        "a ten-second stretch": RandomState("", "", stretch=10.0, speed=20.0, tab=view.TAB_STATISTICS),
    }
    cases: dict[str, Any] = {}
    for name, st in states.items():
        system = st.chain() or chain
        resolved = view.resolve(st, system)
        run = quiet_run(resolved)
        out: dict[str, Any] = {"state": plain(st), "resolved": plain(resolved), "views": []}
        frames(run, early, st.speed)
        out["views"].append(views(run))
        frames(run, late - early, st.speed)
        out["views"].append(views(run))
        cases[name] = out
    opening = view.resolve(RandomState("", ""), chain)
    run = quiet_run(opening)
    frames(run, 60, 1.0)
    target = view.resolve(next(t for t in TRIALS if t.name == "Forces on every mass"), chain)
    view.configure(run, target)
    run.knots.rms = 0.0
    frames(run, 60, 1.0)
    cases["the opening, then forces on every mass"] = {"target": plain(target), "views": [views(run)]}
    return plain({"chain": {"masses": chain.masses, "stiffness": chain.stiffness, "damping": chain.damping},
                  "frame": frame, "early": early, "late": late, "cases": cases})  # fmt: skip


def random_problems() -> dict:
    """Random vibration's practice problems (`course/random_trials.PROBLEMS`)."""
    from vib_tutorial.course.random_trials import PROBLEMS
    from vib_tutorial.view_models.random_vibration import RandomState

    return {"about": "Random vibration's practice problems (course/random_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: RandomState("", "", **setup))}  # fmt: skip


def gyroscope_problems() -> dict:
    """The Gyroscope's practice problems (`course/gyroscope_trials.PROBLEMS`)."""
    from vib_tutorial.course.gyroscope_trials import PROBLEMS, GyroTrial

    return {"about": "The Gyroscope's practice problems (course/gyroscope_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: GyroTrial("", "", **setup))}  # fmt: skip


def gyroscope_views() -> dict:
    """`view_models/gyroscope.py`: each trial's top let go live (`LiveTop`) and run in quarter seconds, its
    precession offered each one; then its texts, the readout, the path from above, the potential (or E_λ), the
    log's points and the steady rates beside them, and the free-body diagram (unscaled). Then the first trial
    pushed and spun on the rim: the push's torque, the rim's, and the diagram with the hand on it. Curves keep
    every `every`-th point and the last."""
    from vib_tutorial.course.gyroscope_trials import TRIALS, Setting
    from vib_tutorial.view_models import gyroscope as view
    from vib_tutorial.view_models.live_top import AXIS, COL, MOMENTUM, LiveTop

    def views(live, log, trial):
        row = live.last()
        if live.on_table:
            pv = view.table_potential_view(live.table, float(row[COL["jellett"]]), row[AXIS], float(row[COL["energy"]]))
        else:
            pv = view.potential_view(live.motion.top, row[MOMENTUM], row[AXIS], float(row[COL["energy"]]))
        path = view.path_view(live)
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, float(row[AXIS][2])))))
        most = max([abs(p.spin) for p in log.points] + [abs(trial.spin_rpm), 100.0]) * 2.0
        prec = view.precession_view(live.motion.top, tilt, log.points, most)
        body = view.free_body(live)
        return {
            "t": live.t,
            "readout": view.readout(live),
            "path": {"x": _thin(path.x, 25), "y": _thin(path.y, 25), "now": path.now, "track": path.track,
                     "size": len(path.x)},
            "potential": {"theta": _thin(pv.theta, 12), "U": _thin(pv.U, 12), "level": pv.level, "now": pv.now,
                          "turns": pv.turns},
            "points": [vars(p) for p in log.points],
            "precession": {"tilt": tilt, "most": most, "spin": _thin(prec.spin, 10), "slow": _thin(prec.slow, 10),
                           "fast": _thin(prec.fast, 10)},
            "free_body": body,
        }  # fmt: skip

    cases = {}
    for trial in TRIALS:
        live, log = LiveTop(trial.motion, trial.round_top), view.PrecessionLog()
        seconds = 4.0 if trial.setting is Setting.CUP else 1.5
        offers = []
        while live.t < seconds - 1e-9:
            live.advance(0.25)
            offers.append(log.offer(live, live.motion.top.polar))
        cases[trial.name] = {
            "state": trial,
            "seconds": seconds,
            "info": view.info(trial.top),
            "table_info": None if trial.round_top is None else view.table_info(trial.round_top),
            "launch_info": view.launch_info(trial.motion, trial.launch),
            "offered": [o is not None for o in offers],
            "views": views(live, log, trial),
        }
    trial = TRIALS[0]
    live, log = LiveTop(trial.motion), view.PrecessionLog()
    live.advance(0.5)
    reach = 0.05
    at = live.last()[AXIS] * reach
    torque = view.push_torque(view.live_mass(live), reach, at, np.array([0.0, 0.01, 0.0]))
    live.push(torque)
    live.advance(0.02)
    pushed = view.free_body(live)
    rim = view.rim_torque(live.motion.top.polar, live.motion.spin, 1)
    live.spin(rim)
    live.advance(0.25)
    hand = {"at": at, "torque": torque, "pushed": pushed, "rim": rim, "spun": views(live, log, trial),
            "about": view.push_torque(0.3, 0.04, np.array([0.01, 0.0, 0.04]), np.array([0.0, 0.02, 0.0]),
                                      np.array([0.0, 0.0, 0.02])),
            "against": view.rim_torque(4e-4, -10.0, -1)}  # fmt: skip
    return plain({"cases": cases, "hand": hand})


def _thin(rows: np.ndarray, every: int) -> np.ndarray:
    """Every `every`-th row, and the last."""
    if len(rows) == 0:
        return rows
    keep = list(range(every - 1, len(rows), every))
    if keep[-1:] != [len(rows) - 1]:
        keep.append(len(rows) - 1)
    return rows[keep]


def gyroscope() -> dict:
    """`core/gyroscope.py`: the tops' moments; steady precession, the least spin, the effective potential and the
    turning points from momenta; let-go motions' momenta, energy, cubic, roots, turning tilts, nutation period, mean
    precession and path; and `TopSimulator` scripted (advance, a push, a spin on the rim, a live change of the top),
    its samples thinned, a symmetric top's and a rectangle's."""
    from vib_tutorial.core import gyroscope as gy

    tops = {
        "disk": gy.Top(),
        "square": gy.Top(0.6, 0.05, 0.035, shape=gy.Shape.SQUARE),
        "rectangle": gy.Top(0.4, 0.06, 0.03, shape=gy.Shape.RECTANGLE, breadth=0.02),
        "moon": gy.Top(0.8, 0.05, 0.04, gravity=1.62),
    }
    out_tops = {}
    for name, top in tops.items():
        out_tops[name] = {
            "top": top,
            "symmetric": top.symmetric,
            "polar": top.polar,
            "plate": top.plate,
            "transverse": top.transverse,
            "second": top.second,
            "corner": top.corner,
            "weight_moment": top.weight_moment,
            "sleeping_spin": top.sleeping_spin,
        }
    disk = tops["disk"]
    rpm = gy.RPM
    steady = [
        {
            "rpm": round(w / rpm, 6),  # the spin in rpm and π/2 named: a port starts from the numbers used
            "flat": th == math.pi / 2,
            "tilt": th,
            "rates": list(gy.steady_precession(disk, w, th)),
            "least": gy.least_spin(disk, th),
        }
        for w, th in [
            (2000 * rpm, 0.5),
            (300 * rpm, 1.0),
            (40 * rpm, 0.5),
            (1500 * rpm, math.pi / 2),
            (1500 * rpm, 2.0),
            (-900 * rpm, 0.3),
            (0.0, math.pi / 2),
        ]
    ]
    theta = np.linspace(0.1, 3.0, 30)
    potential = {"theta": theta, "U": gy.effective_potential(disk, 0.004, 0.003, theta)}
    turning = [
        {"p_psi": a, "p_phi": b, "energy": e, "tilts": list(gy.turning_points(disk, a, b, e))}
        for a, b, e in [(0.004, 0.003, 0.15), (0.01, 0.0095, 0.148), (0.002, 0.0, 0.05), (0.004, 0.003, 0.0)]
    ]
    motions = {}
    for name, (top, w, th, launch, rate) in {
        "fast, at rest": ("disk", 2000 * rpm, 0.5, gy.Launch.REST, 0.0),
        "slow steady": ("disk", 1500 * rpm, 0.8, gy.Launch.SLOW, 0.0),
        "fast steady": ("square", 1200 * rpm, 0.6, gy.Launch.FAST, 0.0),
        "loops": ("disk", 900 * rpm, 0.7, gy.Launch.SET, -3.0),
        "waves": ("disk", 900 * rpm, 0.7, gy.Launch.SET, 4.0),
        "slow, at rest": ("moon", 300 * rpm, 1.2, gy.Launch.REST, 0.0),
        "no steady": ("disk", 40 * rpm, 0.5, gy.Launch.FAST, 0.0),
        "no gravity": ("disk", 600 * rpm, 0.6, gy.Launch.SET, 2.0),
    }.items():
        t = tops[top] if name != "no gravity" else gy.Top(gravity=0.0)
        m = gy.Motion.launched(t, w, th, launch, rate)
        u = np.linspace(-0.9, 0.9, 7)
        motions[name] = {
            "top": t,
            "spin": w,
            "rpm": round(w / rpm, 6),
            "tilt": th,
            "launch": launch.name,
            "rate": rate,
            "precession": m.precession,
            "spin_momentum": m.spin_momentum,
            "vertical_momentum": m.vertical_momentum,
            "energy": m.energy,
            "total_energy": m.total_energy,
            "angular_momentum": m.angular_momentum(),
            "cubic": list(m.cubic()),
            "roots": list(m.roots()),
            "turning": list(m.turning()),
            "steady": m.steady,
            "nutation_period": m.nutation_period(),
            "mean_precession": m.mean_precession(),
            "path": m.path().name,
            "u": u,
            "precession_rate": m.precession_rate(u),
            "f": m.f(u),
            "theta": theta,
            "potential": m.effective_potential(theta),
        }
    runs = {}
    for name, (top, w, th, launch, rate, script) in {
        "a disk": (
            "disk",
            1500 * rpm,
            0.5,
            gy.Launch.REST,
            0.0,
            [
                ("advance", 0.3),
                ("push", [0.0, 0.02, 0.01], 0.05),
                ("advance", 0.2),
                ("axial", 0.004),
                ("advance", 0.25),
                ("axial", 0.0),
                ("top", "moon"),
                ("advance", 0.2),
            ],
        ),
        "a rectangle": (
            "rectangle",
            1200 * rpm,
            0.4,
            gy.Launch.REST,
            0.0,
            [("advance", 0.4), ("push", [0.01, 0.0, 0.0], 0.03), ("advance", 0.3)],
        ),
        "upright, slow": ("square", 400 * rpm, 0.05, gy.Launch.REST, 0.0, [("advance", 0.6)]),
    }.items():
        sim = gy.TopSimulator(gy.Motion.launched(tops[top], w, th, launch, rate))
        steps = []
        for op in script:
            if op[0] == "advance":
                s = sim.advance(op[1])
                rows = np.column_stack([s.t, s.axis, s.mark, s.energy, s.momentum, s.work])
                steps.append({"op": "advance", "duration": op[1], "count": len(s.t), "rows": _thin(rows, 25)})
            elif op[0] == "push":
                sim.push(tuple(op[1]), op[2])
                steps.append({"op": "push", "torque": op[1], "duration": op[2]})
            elif op[0] == "axial":
                sim.axial = op[1]
                steps.append({"op": "axial", "torque": op[1]})
            else:
                jump = sim.set_top(tops[op[1]])
                steps.append({"op": "top", "top": tops[op[1]], "jump": jump})
            steps[-1]["after"] = {
                "q": list(sim.q),
                "L": list(sim.L),
                "t": sim.t,
                "h": sim.h,
                "work": sim.work,
                "energy": sim.energy(),
                "omega": list(sim.omega()),
                "axis": list(sim.axis()),
            }
        runs[name] = {
            "top": tops[top],
            "spin": w,
            "rpm": round(w / rpm, 6),
            "tilt": th,
            "launch": launch.name,
            "rate": rate,
            "h": None,
            "steps": steps,
        }
    return plain(
        {
            "rpm": rpm,
            "tops": out_tops,
            "steady": steady,
            "potential": potential,
            "turning": turning,
            "motions": motions,
            "runs": runs,
        }
    )


def sliding_top() -> dict:
    """`core/sliding_top.py`: round tops (the disk on a round tip, a square, a tippe top), their tilts, Jellett's J,
    E_J, the end spins, the turning spin, the least and rolling tilts and friction's rate; the launch state; and
    `SlidingSimulator` scripted (advance, a push, a spin on the rim, a live change), its samples thinned, to the
    events (the rim touching)."""
    from vib_tutorial.core import gyroscope as gy
    from vib_tutorial.core import sliding_top as st

    tops = {
        "disk": st.RoundTop.disc(gy.Top(), 0.005, 0.3),
        "square": st.RoundTop.disc(gy.Top(0.6, 0.05, 0.035, shape=gy.Shape.SQUARE), 0.008, 0.2),
        "tippe": st.RoundTop.tippe(0.02, 0.015, 0.003, 0.95, 0.3),
        "heavy tippe": st.RoundTop.tippe(0.05, 0.02, 0.002, 1.2, 0.5, 9.81),
    }
    theta = np.linspace(0.0, 3.0, 25)
    out = {}
    for name, top in tops.items():
        J = top.jellett(100.0, 0.2)
        out[name] = {
            "top": top,
            "weight": top.weight,
            "alpha": top.alpha,
            "ratio": top.ratio,
            "inverts": top.inverts,
            "height": [top.height(th) for th in (0.0, 0.5, 1.5)],
            "rim_tilt": top.rim_tilt(),
            "J": J,
            "least_energy": top.least_energy(J, theta),
            "end_spin": [top.end_spin(J, True), top.end_spin(J, False)],
            "turning_spin": top.turning_spin(),
            "least_tilt": top.least_tilt(J),
            "rolling_tilt": top.rolling_tilt(),
            "contact_rate": top.contact_rate(),
            "launch": st.launch_state(top, 100.0, 0.2),
        }
    runs = {}
    for name, (top, w, th, script) in {
        "a disk rising": (
            "disk",
            150.0,
            0.3,
            [
                ("advance", 0.15),
                ("push", [0.0, 0.004, 0.0], 0.05),
                ("advance", 0.1),
                ("axial", 0.002),
                ("advance", 0.1),
                ("axial", 0.0),
                ("top", "disk, slippery"),
                ("advance", 0.1),
            ],
        ),
        "a tippe top": ("tippe", 200.0, 0.1, [("advance", 0.3)]),
        "a slow disk falls": ("disk", 5.0, 0.6, [("advance", 1.0)]),
    }.items():
        sim = st.SlidingSimulator(tops[top], w, th)
        steps = []
        for op in script:
            if op[0] == "advance":
                s = sim.advance(op[1])
                rows = np.column_stack(
                    [
                        s.t,
                        s.axis,
                        s.mark,
                        s.centre,
                        s.contact,
                        s.energy,
                        s.work,
                        s.jellett,
                        s.normal,
                        s.friction,
                        s.momentum,
                        s.slip,
                        s.hand,
                    ]
                )
                steps.append({"op": "advance", "duration": op[1], "count": len(s.t), "rows": _thin(rows, 20)})
            elif op[0] == "push":
                sim.push(tuple(op[1]), op[2])
                steps.append({"op": "push", "torque": op[1], "duration": op[2]})
            elif op[0] == "axial":
                sim.axial = op[1]
                steps.append({"op": "axial", "torque": op[1]})
            else:
                changed = replace(tops["disk"], friction=0.1, mass=0.6)
                steps.append({"op": "top", "top": changed, "jump": sim.set_top(changed)})
            steps[-1]["after"] = {
                "state": list(sim.state),
                "t": sim.t,
                "h": sim.h,
                "stride": sim.stride,
                "event": None if sim.event is None else sim.event.name,
                "spin": sim.spin(),
            }
        runs[name] = {"top": tops[top], "spin": w, "tilt": th, "steps": steps}
    return plain({"theta": theta, "tops": out, "runs": runs})


def live_top() -> dict:
    """`view_models/live_top.py`: the top live, scripted in its cup and on a table: let go, run, a push, the hand on
    the rim and off, a live change it carries and one it can't (the shape), the books; the record thinned (every
    `every`-th row and the last), its marks, the change's time and the energy view."""
    from vib_tutorial.core import gyroscope as gy
    from vib_tutorial.core import sliding_top as st
    from vib_tutorial.view_models.live_top import LiveTop

    rpm = gy.RPM
    disk = gy.Top()
    tops = {"disk": disk, "heavy": replace(disk, mass=0.8), "square": replace(disk, shape=gy.Shape.SQUARE)}
    tables = {
        "round tip": st.RoundTop.disc(disk, 0.005, 0.3),
        "slippery": st.RoundTop.disc(disk, 0.005, 0.1),
        "rounder": st.RoundTop.disc(disk, 0.008, 0.3),
    }
    scripts = {
        "in the cup": (
            ("disk", 1500, 0.5, None),
            [
                ("advance", 0.4),
                ("push", [0.0, 0.02, 0.01]),
                ("advance", 0.3),
                ("spin", 0.004),
                ("advance", 0.3),
                ("spin", 0.0),
                ("top", "heavy", None),
                ("top", "square", None),
                ("advance", 0.3),
            ],
        ),
        "on a table": (
            ("disk", 150 / rpm, 0.3, "round tip"),
            [
                ("advance", 0.2),
                ("push", [0.0, 0.004, 0.0]),
                ("advance", 0.1),
                ("top", "disk", "slippery"),
                ("top", "disk", "rounder"),
                ("spin", 0.002),
                ("advance", 0.1),
            ],
        ),
    }
    out = {}
    for name, ((top, n, tilt, table), script) in scripts.items():
        motion = gy.Motion(tops[top], n * rpm, tilt)
        live = LiveTop(motion, None if table is None else tables[table])
        steps = []
        for op in script:
            if op[0] == "advance":
                steps.append({"op": "advance", "duration": op[1], "kept": live.advance(op[1])})
            elif op[0] == "push":
                live.push(op[1])
                steps.append({"op": "push", "torque": op[1]})
            elif op[0] == "spin":
                live.spin(op[1])
                steps.append({"op": "spin", "torque": op[1]})
            else:
                carried = live.set_top(tops[op[1]], None if op[2] is None else tables[op[2]])
                steps.append(
                    {
                        "op": "top",
                        "top": tops[op[1]],
                        "table": None if op[2] is None else tables[op[2]],
                        "carried": carried,
                    }
                )
            steps[-1]["after"] = {
                "t": live.t,
                "held": live.held,
                "changed_at": live.changed_at,
                "changes": live.changes,
                "size": live.record.size,
            }
        size = live.record.size
        every = 40
        keep = list(range(0, size, every)) + ([size - 1] if (size - 1) % every else [])
        view = live.energy_view()
        assert view is not None
        out[name] = {
            "motion": {"top": tops[top], "rpm": n, "tilt": tilt},
            "table": None if table is None else tables[table],
            "steps": steps,
            "every": every,
            "t": live.record.t[keep],
            "rows": live.record.y[keep],
            "edits": list(live.edits),
            "stopped": live.stopped,
            "energy": {
                "rows": [[r.name, r.value, r.role] for r in view.rows],
                "residual": view.residual,
                "text": view.text,
            },
        }
    return plain(out)


def torsional() -> dict:
    """`core/torsional.py`, the start-up's motor and `core/torsional_run.py`: the presets and edited trains, their
    speeds, matrices, referred and rigid-geared trains, modes, Holzer walks, sources, order lines, criticals, steady
    responses and response speeds; Kloss's torque for each kind of motor, the drag and the steady slip; and
    `TrainSimulator` scripted (a start on the line, a drive's run-up with a new speed, live changes and the hand, a
    synchronous start), its samples thinned."""
    from vib_tutorial.core import torsional as tv
    from vib_tutorial.core import torsional_run as tr
    from vib_tutorial.core import torsional_startup as ts

    fan, comp, gen = (p.train for p in tv.PRESETS)
    trains = {
        "fan": fan,
        "compressor": comp,
        "genset": gen,
        "fan, a disk added": fan.inserted(0),
        "compressor, a disk added past the mesh": comp.inserted(2),
        "compressor, the bull gear removed": comp.removed(1),
        "genset, the last disk removed": gen.removed(8),
        "fan, stiffer and heavier": fan.with_disc(1, tv.Disc("Fan", 14.0, 3.0)).with_link(
            0, tv.Shaft(2.4e5, 30.0, "Coupling")
        ),
        "two meshes": tv.DriveTrain(
            (
                tv.Disc("Motor", 4.0),
                tv.Disc("Gear", 0.4),
                tv.Disc("Pinion", 0.1),
                tv.Disc("Gear 2", 0.2),
                tv.Disc("Load", 1.5, 0.3),
            ),
            (
                tv.Shaft(3e5, 10.0),
                tv.Mesh(40, 20, 0.12, 8e8, 1e4, 1e-6, "First mesh"),
                tv.Shaft(1.5e5, 5.0),
                tv.Mesh(18, 54, 0.05, 6e8, 8e3, 0.0, "Second mesh"),
            ),
            tv.Excitation(4, ((1.0, 15.0), (2.5, 4.0), (0.0, 3.0)), "Load"),
        ),
    }
    out_trains = {}
    for name, train in trains.items():
        m, c, k = train.matrices()
        ms = tv.modes(train)
        top = 3600.0
        try:
            rigid = train.rigid_gears()
            rigid_out = {"discs": rigid.discs, "links": rigid.links, "hz": tv.natural_hz(rigid)}
        except ValueError as err:
            rigid_out = {"error": str(err)}
        rpm = np.linspace(20.0, top, 13)
        fr = tv.forced_response(train, rpm)
        out_trains[name] = {
            "train": train,
            "speeds": train.speeds,
            "M": m,
            "C": c,
            "K": k,
            "referred": train.referred(),
            "rigid": rigid_out,
            "meshes": train.meshes,
            "modes": [
                {"freq_hz": md.freq_hz, "zeta": md.zeta, "shape": md.shape, "twist": md.twist, "link": md.link}
                for md in ms
            ],
            "holzer": [
                {
                    "omega": w,
                    "angles": hw.angles,
                    "torques": hw.torques,
                    "residual": hw.residual,
                    "inertia": hw.inertia,
                    "share": hw.share,
                }
                for w in (0.0, 100.0, 2 * math.pi * ms[0].freq_hz, 900.0)
                for hw in [tv.holzer(train, w)]
            ],
            "sources": tv.sources(train),
            "order_lines": tv.order_lines(train),
            "top_rpm": top,
            "criticals": tv.criticals(train, top),
            "rpm": rpm,
            "torque": fr.torque,
            "angle": fr.angle,
            "total": fr.total(),
            "response_speeds": tv.response_speeds(train, top, 30),
            "pulses": [
                {"disc": p.disc, "order": p.order, "sine": p.sine, "rate": p.rate, "weights": p.weights, "name": p.name}
                for p in tr.pulses(train)
            ],
        }
    shapes = [
        [tv.PRESETS[0].train, trains["fan, stiffer and heavier"]],
        [tv.PRESETS[0].train, trains["fan, a disk added"]],
        [tv.PRESETS[1].train, trains["two meshes"]],
        [trains["two meshes"], trains["two meshes"].with_link(1, tv.Mesh(41, 20, 0.12, 8e8))],
        [trains["two meshes"], trains["two meshes"].with_link(2, tv.Mesh(40, 20, 0.12, 8e8))],
    ]
    motors = {
        "induction": ts.FAN_START.motor,
        "synchronous": ts.COMPRESSOR_START.motor,
        "drive": dataclasses.replace(ts.FAN_START.motor, kind=ts.MotorKind.DRIVE, transient=0.0),
        "six poles at 60 Hz": ts.Motor(
            ts.MotorKind.INDUCTION, 60.0, 3, 900.0, 0.15, transient=200.0, time_constant=0.08
        ),
    }
    torques = {}
    for name, motor in motors.items():
        rows = []
        for t, angle, speed, on, sync, base in [
            (0.0, 0.0, 0.0, False, None, None),
            (0.013, 0.4, 30.0, False, None, None),
            (0.2, 12.0, 140.0, True, None, None),
            (0.05, 3.0, 150.0, False, 120.0, motor.sync_speed),
            (1.1, 80.0, 160.0, True, 158.0, None),
        ]:
            rows.append(
                {
                    "t": t,
                    "angle": angle,
                    "speed": speed,
                    "field_on": on,
                    "sync": sync,
                    "base": base,
                    "torque": list(motor.torque(t, angle, speed, on, sync, base)),
                }
            )
        torques[name] = {
            "motor": motor,
            "sync_speed": motor.sync_speed,
            "sync_rpm": motor.sync_rpm,
            "cage": [list(motor.cage(s)) for s in (0.0, 0.01, 0.2, 0.7, 1.0, -0.05)],
            "pulsation_hz": [motor.pulsation_hz(s) for s in (0.0, 0.3, 1.0)],
            "torques": rows,
        }
    drags = [
        {
            "train": name,
            "motor": mname,
            "load": load,
            "speed": speed,
            "drag": ts.drag(trains[name], ts.StartUp(motors[mname], load), speed),
            "slip": tr.steady_slip(trains[name], motors[mname], load, speed),
        }
        for name, mname, load, speed in [
            ("fan", "induction", 300.0, 150.0),
            ("compressor", "synchronous", 600.0, 157.0),
            ("two meshes", "drive", 50.0, 80.0),
            ("fan", "drive", 3000.0, 150.0),
            ("fan", "drive", 0.0, 0.0),
        ]
    ]
    runs = {}
    for name, (train, motor, load, rpm, script) in {
        "fan on the line": (
            fan,
            ts.FAN_START.motor,
            300.0,
            None,
            [("advance", 0.6), ("hand", 1, -200.0), ("advance", 0.1), ("hand", 1, 0.0), ("advance", 0.2)],
        ),
        "compressor on a drive": (
            comp,
            dataclasses.replace(ts.FAN_START.motor, kind=ts.MotorKind.DRIVE, breakdown=6000.0, transient=0.0),
            600.0,
            400.0,
            [
                ("advance", 0.06),
                ("speed", 700.0),
                ("advance", 0.05),
                ("train", comp.with_link(0, tv.Shaft(7e5, 25.0, "Low-speed coupling"))),
                ("advance", 0.04),
                ("train", comp.inserted(0)),
                (
                    "motor",
                    dataclasses.replace(ts.FAN_START.motor, kind=ts.MotorKind.DRIVE, breakdown=7000.0, transient=0.0),
                    400.0,
                ),
                ("advance", 0.04),
            ],
        ),
        "compressor's synchronous start": (comp, ts.COMPRESSOR_START.motor, 600.0, None, [("advance", 0.12)]),
        "genset on a drive": (
            gen,
            dataclasses.replace(ts.FAN_START.motor, kind=ts.MotorKind.DRIVE, breakdown=40000.0, transient=0.0),
            2000.0,
            300.0,
            [
                ("advance", 0.3),
                ("hand", 4, 500.0),
                ("advance", 0.05),
                ("hand", 4, 0.0),
                ("speed", 250.0),
                ("advance", 0.2),
            ],
        ),
    }.items():
        sim = tr.TrainSimulator(train, motor, load, rpm)
        steps = [{"op": "start", "h": sim.h, "ramp": [sim.ramp.t0, sim.ramp.start, sim.ramp.rate, sim.ramp.to]}]
        for op in script:
            if op[0] == "advance":
                s = sim.advance(op[1])
                rows = np.column_stack(
                    [
                        s.t,
                        s.angles,
                        s.speeds,
                        s.links,
                        s.motor,
                        s.load,
                        s.stored,
                        s.motor_work,
                        s.load_work,
                        s.pulse_work,
                        s.hand_work,
                        s.lost,
                        s.changes,
                    ]
                )
                steps.append(
                    {
                        "op": "advance",
                        "duration": op[1],
                        "count": len(s.t),
                        "rows": _thin(rows, max(len(rows) // 25, 1)),
                    }
                )
            elif op[0] == "hand":
                sim.hand(op[1], op[2])
                steps.append({"op": "hand", "disc": op[1], "torque": op[2]})
            elif op[0] == "speed":
                sim.set_speed(op[1])
                steps.append({"op": "speed", "rpm": op[1]})
            elif op[0] == "train":
                kept = sim.set_train(op[1])
                steps.append({"op": "train", "train": op[1], "kept": kept})
            else:
                sim.set_motor(op[1], op[2])
                steps.append({"op": "motor", "motor": op[1], "load": op[2]})
            now = sim.now()
            steps[-1]["after"] = {
                "t": sim.t,
                "h": sim.h,
                "z": sim.z,
                "rpm": sim.rpm,
                "sync_rpm": sim.sync_rpm,
                "set_rpm": sim.set_rpm,
                "field_on": sim.field_on,
                "ramp": [sim.ramp.t0, sim.ramp.start, sim.ramp.rate, sim.ramp.to],
                "stored": sim.stored(),
                "changes": sim.changes,
                "now": [now.links[0], now.motor[0], now.load[0], now.motor_work[0], now.lost[0]],
                "damped": [d.damping for d in sim.damped().discs],
                "damped_at": [d.damping for d in sim.damped(900.0).discs],
            }
        runs[name] = {"train": train, "motor": motor, "load": load, "rpm": rpm, "steps": steps}
    return plain(
        {
            "trains": out_trains,
            "same_shape": [{"a": a, "b": b, "same": tr.same_shape(a, b)} for a, b in shapes],
            "two_inertia_hz": tv.two_inertia_hz(2.0, 10.0, 1.8e5),
            "separation": tv.separation(1569.0, 1480.0),
            "presets": [{"name": p.name, "operating_rpm": p.operating_rpm, "top_rpm": p.top_rpm} for p in tv.PRESETS],
            "starts": {"fan": ts.FAN_START, "compressor": ts.COMPRESSOR_START},
            "motors": torques,
            "drags": drags,
            "runs": runs,
        }
    )


def live_train() -> dict:
    """`view_models/live_train.py`: the train live, scripted: the fan on its drive run up in frames, a new speed, a
    live change, the hand on and off, a change of shape and another kind of motor it refuses, a new motor; the
    compressor's synchronous start with a change of the excitation (the same orders) and of the mesh's error (other
    orders); the record thinned (every `every`-th row and the last), its marks, the change's time, the tracker's
    points and the energy view."""
    from vib_tutorial.core import torsional as tv
    from vib_tutorial.core import torsional_startup as ts
    from vib_tutorial.view_models import live_train as lt

    fan, comp, _ = (p.train for p in tv.PRESETS)
    heavier = fan.with_disc(1, tv.Disc("Fan", 12.0, 2.0))
    louder = comp.with_(excitation=tv.Excitation(3, ((1.0, 35.0),), "Compressor"))
    quiet = louder.with_link(1, replace(comp.links[1], error=0.0))
    scripts = {
        "the fan on its drive": (
            (fan, lt.DRIVE, 300.0, 1480.0),
            [
                ("frames", 60),
                ("advance", 0.5),
                ("speed", 1569.0),
                ("frames", 60),
                ("train", heavier),
                ("advance", 0.5),
                ("hand", 1, -150.0),
                ("frames", 6),
                ("hand", 1, 0.0),
                ("advance", 0.3),
                ("train", fan.inserted(0)),
                ("motor", ts.FAN_START.motor, 300.0),
                ("motor", replace(lt.DRIVE, breakdown=2000.0), 350.0),
                ("advance", 0.4),
            ],
        ),
        "the compressor's synchronous start": (
            (comp, ts.COMPRESSOR_START.motor, 600.0, None),
            [
                ("advance", 0.1),
                ("train", louder),
                ("advance", 0.06),
                ("train", quiet),
                ("advance", 0.06),
            ],
        ),
    }
    out = {}
    for name, ((train, motor, load, rpm), script) in scripts.items():
        live = lt.LiveTrain(train, motor, load, rpm)
        steps = []
        for op in script:
            if op[0] == "frames":
                kept = sum(live.advance(1 / 60) for _ in range(op[1]))
                steps.append({"op": "frames", "count": op[1], "kept": kept})
            elif op[0] == "advance":
                steps.append({"op": "advance", "duration": op[1], "kept": live.advance(op[1])})
            elif op[0] == "speed":
                live.set_speed(op[1])
                steps.append({"op": "speed", "rpm": op[1]})
            elif op[0] == "train":
                steps.append({"op": "train", "train": op[1], "carried": live.set_train(op[1])})
            elif op[0] == "motor":
                steps.append({"op": "motor", "motor": op[1], "load": op[2], "carried": live.set_motor(op[1], op[2])})
            else:
                live.hand(op[1], op[2])
                steps.append({"op": "hand", "disc": op[1], "torque": op[2]})
            steps[-1]["after"] = {
                "t": live.t,
                "held": live.held,
                "changed_at": live.changed_at,
                "size": live.record.size,
                "h": live.sim.h,
                "points": len(live.tracker.points),
            }
        size = live.record.size
        every = 40
        keep = list(range(0, size, every)) + ([size - 1] if (size - 1) % every else [])
        view = live.energy_view()
        assert view is not None
        out[name] = {
            "start": {"train": train, "motor": motor, "load": load, "rpm": rpm},
            "steps": steps,
            "columns": lt.columns(train.n),
            "every": every,
            "t": live.record.t[keep],
            "rows": live.record.y[keep],
            "edits": list(live.edits),
            "points": [{"t": p.t, "rpm": p.rpm, "swing": p.swing, "steady": p.steady} for p in live.tracker.points],
            "orders": live.tracker.orders,
            "energy": {  # what it closes to is rounding, which BLAS's kernels round differently
                "rows": [[r.name, r.value, r.role] for r in view.rows],
                "text": view.text.split(" It closes to")[0],
            },
        }
    return plain(out)


def torsional_problems() -> dict:
    """Torsional vibration's practice problems (`course/torsional_trials.PROBLEMS`)."""
    from vib_tutorial.course.torsional_trials import PROBLEMS, TorsionalTrial

    return {"about": "Torsional vibration's practice problems (course/torsional_trials.PROBLEMS)",
            "cases": _problems(PROBLEMS, lambda setup: TorsionalTrial("", "", **setup))}  # fmt: skip


def torsional_views() -> dict:
    """`view_models/torsional.py`: each trial's train run live (`LiveTrain`, started as the page starts it) for a
    while in 0.05 s steps, its twist scale and the picked disk's arcs updated each; then its state's numbers (the
    motor, the running and top speeds), the picker's items and every element's boxes, the orders, what can be added
    or removed, the layout, the drawing and the free-body diagram (scaled and not), the interference diagram with
    and without the theory, the response with the steady one at a few speeds, the mode shapes, Holzer's walks and
    curve, the strip and the readout. Then the fan twisted by hand, and the editing helpers."""
    from vib_tutorial.course.torsional_trials import TRIALS, TorsionalTrial
    from vib_tutorial.view_models import torsional as view
    from vib_tutorial.view_models.free_body import ArrowScale
    from vib_tutorial.view_models.live_train import LiveTrain

    def body(fb) -> dict:
        """A free body with its torques in one list, the arrows' then the net: compared on the largest's scale, as
        the net on a gear cancels a mesh's torques, which each BLAS rounds its own way."""
        d = plain(fb)
        rows = [*d["arrows"], d["net"]]
        d["values"] = [r.pop("value") for r in rows]
        return d

    def panels(live, state, twist, arcs):
        train = live.train
        link = min(state.element // 2, train.n - 2) if state.element % 2 == 0 else state.element // 2
        disc = state.element // 2
        top = state.top_rpm()
        rpm = np.linspace(top / 5, top, 5)
        steady = view.steady_response(live.sim, rpm)
        log = view.HolzerLog()
        for hz in (5.0, 40.0, 52.3, 300.0):
            log.walk(train, hz)
        ms = view.mode_shapes(train)
        strip = view.strip(live, link, 5.0)
        return {
            "link": link,
            "disc": disc,
            "drawing": view.drawing(live),
            "drawing_scaled": view.drawing(live, twist),
            "free_bodies": [body(view.free_body(live, i)) for i in range(train.n)],
            "free_body_scaled": body(view.free_body(live, disc, arcs)),
            "criticals": view.criticals(live, link, top, False),
            "criticals_theory": view.criticals(live, link, top, True),
            "response": view.response(live, link, rpm, steady),
            "modes": ms,
            "holzer": view.holzer_view(train, log, 400.0, False),
            "holzer_curve": {k: (_thin(v, 20) if k in ("hz", "share") else v)
                             for k, v in vars(view.holzer_view(train, log, 400.0, True)).items()},
            "strip": {"size": strip.t.size, "t": _thin(strip.t, 50), "torque": _thin(strip.torque, 50),
                      "high": _thin(strip.high, 50), "low": _thin(strip.low, 50), "rpm": _thin(strip.rpm, 50),
                      "marks": strip.marks},
            "readout": view.readout(live, link),
        }  # fmt: skip

    cases = {}
    for trial in TRIALS:
        train = trial.drive_train()
        live = LiveTrain(train, trial.drive_motor(), trial.load, trial.rpm)
        twist, arcs = view.TwistScale(), ArrowScale(1.0)
        disc = trial.element // 2
        seconds = 1.0 if train.meshes else 2.0
        while live.t < seconds - 1e-9:
            live.advance(0.05)
            view.drawing(live, twist)
            view.free_body(live, disc, arcs)
        cases[trial.name] = {
            "state": trial,
            "seconds": seconds,
            "motor": trial.drive_motor(),
            "running_rpm": trial.running_rpm(),
            "top_rpm": trial.top_rpm(),
            "load": trial.load,
            "names": view.element_names(train),
            "boxes": [view.element_boxes(train, e) for e in range(2 * train.n - 1)],
            "orders": view.order_names(train),
            "can_add": view.can_add(train),
            "can_remove": [view.can_remove(train, i) for i in range(train.n)],
            "layout": view.layout(train),
            "panels": panels(live, trial, twist, arcs),
        }
    # the fan twisted by hand, and the editing helpers
    trial = TRIALS[0]
    live = LiveTrain(trial.drive_train(), trial.drive_motor(), trial.load, trial.rpm)
    live.advance(0.5)
    torque = view.hand_torque(live.motor.breakdown, 0.2)
    live.hand(1, torque)
    live.advance(0.05)
    held = body(view.free_body(live, 1))
    live.hand(1, 0.0)
    live.advance(0.1)
    fan = trial.drive_train()
    comp = TorsionalTrial(preset="Geared compressor").drive_train()
    edits = {
        "fan inertia": view.edited(fan, 2, 0, 12.0),
        "fan damping": view.edited(fan, 2, 1, 3.0),
        "coupling stiffness": view.edited(fan, 1, 0, 90.0),
        "coupling damping": view.edited(fan, 1, 1, 40.0),
        "mesh stiffness": view.edited(comp, 3, 0, 1500.0),
        "mesh error": view.edited(comp, 3, 1, 3.5),
        "amplitude": view.with_amplitude(comp, 0, 35.0),
    }
    return plain(
        {
            "cases": cases,
            "hand": {
                "torque": torque,
                "held": held,
                "let_go": body(view.free_body(live, 1)),
                "readout": view.readout(live, 0),
            },
            "edits": edits,
            "fmt": [view.fmt_torque(t) for t in (0.0, 1.234, -56.7, 6012.0, 1.5e6)],
        }
    )


def _id_cases() -> dict:
    """Identification's inputs: a chain's receptance column at the first mass on a line grid with a little noise (a
    fixed seed; the noisy H itself is kept, so the Rust reads it rather than drawing), LSCF's top order for each: the
    chain at 0.1 %, two close modes at 0.1 %, the chain at 0.3 % (noise poles crowd in)."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core.measurement import transfer

    rng = np.random.default_rng(7)
    chain = ChainSystem(np.array([1.0, 1.5, 2.0]), np.full(3, 4000.0), np.array([1.0, 2.0, 1.5]))
    close = ChainSystem(np.ones(4), np.array([4000.0, 150.0, 4000.0, 150.0]), np.full(4, 0.6))
    cases = {}
    for name, system, top, df, noise, order in (
        ("chain", chain, 40.0, 0.1, 0.001, 24),
        ("close", close, 25.0, 0.05, 0.001, 24),
        ("noisy", chain, 40.0, 0.1, 0.003, 30),
    ):
        freqs = np.arange(0.0, top + df / 2, df)
        H = transfer(system, 1j * 2 * np.pi * freqs, 0)
        scale = noise * np.abs(H).max(axis=0)
        H = H + scale * (rng.standard_normal(H.shape) + 1j * rng.standard_normal(H.shape)) / np.sqrt(2)
        cases[name] = (system, freqs, H, (0.5, top), order)
    return cases


def identification() -> dict:
    """`core/identification.py`: on `_id_cases`' FRFs, the peaks, peak picking, the circle fit, LSCF's and LSRF's
    stabilization (each order's poles, their stability and runs), the automatic choice, LSFD (real and complex
    residues) on it, the fitted FRF, the match with the exact modes and the MAC matrix (at every mass and at two),
    each mode's complexity, and real-mode LSFD; SciPy's peaks and prominences on a vector with a flat top; and
    `%.3g` on a few values."""
    import scipy.signal

    from vib_tutorial.core import identification as ident
    from vib_tutorial.core.modal import modal_analysis

    def stab_plain(st: Any) -> dict:
        return {
            "orders": st.orders,
            "poles": [_complex(p) for p in st.poles],
            "status": [[s.name for s in row] for row in st.status],
            "runs": [r.tolist() for r in st.runs],
        }

    cases: dict[str, Any] = {}
    for name, (system, freqs, H, band, order) in _id_cases().items():
        result = modal_analysis(system)
        stab = ident.lscf(freqs, H, band, order)
        chosen = ident.auto_select(stab)
        poles = [stab.pole(o, i) for o, i in chosen]
        fitted = ident.lsfd(freqs, H, band, poles)
        mask = ident.band_mask(freqs, band)
        modes, fit = ident.real_mode_lsfd(freqs[mask], H[mask], poles)
        at_two = [ident.IdentifiedMode(m.pole, m.plus[[0, 2]], m.minus[[0, 2]]) for m in fitted.modes]
        cases[name] = {
            "inputs": {
                "chain": plain(system),
                "freqs": freqs,
                "H": _complex(H),
                "band": list(band),
                "order": order,
            },
            "outputs": {
                "indicator": ident.mode_indicator(H),
                "peaks": [plain(pk) for pk in ident.find_peaks(freqs, H, band, 6)],
                "peak": plain(ident.peak_picking(freqs, H, band, 6)),
                "circle": plain(ident.circle_fit(freqs, H, band, 6)),
                "lscf": stab_plain(stab),
                "lsrf": stab_plain(ident.lsrf(freqs, H, band, 12)),
                "chosen": [list(c) for c in chosen],
                "lsfd": plain(fitted),
                "complex_lsfd": plain(ident.lsfd(freqs, H, band, poles, real=False)),
                "synthesized": _complex(fitted.synthesize(freqs[1::7])),
                "shifted": plain(fitted.shifted(0.3)),
                "matches": [plain(m) for m in ident.match_modes(fitted.modes, result, band[1])],
                "mac": ident.mac_matrix(fitted.modes, result),
                "mac_at": ident.mac_matrix(at_two, result, [0, 2]),
                "complexity": [plain(ident.complexity(m.shape)) for m in fitted.modes],
                "real_modes": [plain(m) for m in modes],
                "real_fit": _complex(fit),
            },
        }
    x = np.array([0.0, 1.0, 3.0, 3.0, 3.0, 1.0, 2.0, 0.5, 0.6, 0.55, 4.0, 4.0, 1.0, 0.0, 2.5, 2.4, 2.6, 0.0])
    found, props = scipy.signal.find_peaks(x, prominence=0.05)
    cases["peaks"] = {"inputs": {"x": x}, "outputs": {"peaks": found.tolist(), "prominences": props["prominences"]}}
    values = [0.0004567, 0.001234, 0.98765, 9.9951, 12.345, 123.4, 999.6, 1234.5, -45.67, 3.0]
    cases["g3"] = {"inputs": {"values": values}, "outputs": {"text": [f"{v:.3g}" for v in values]}}
    return {"about": "the Virtual modal test's identification (core/identification.py)", "cases": plain(cases)}


class _KeyedReplay:
    """NumPy's generators as the Virtual modal test's live run keys them, replaced by a sequence the Rust replays
    (`tests/live_modal_test.rs`): the kth normal √2 sin(1.3 (k + o) + 0.4), the offset o 0 for an integer seed and
    1000 + 7919 b + 104729 r for a key [seed, b, r]; a shape's normals row by row."""

    def __init__(self, key) -> None:
        if isinstance(key, (list, tuple)):  # [seed, b, r], or OMA's [seed, marks]: r 0
            b, r = (key[1], key[2]) if len(key) == 3 else (key[1], 0)
            self.k = 1000 + 7919 * int(b) + 104729 * int(r)
        else:
            self.k = 0

    def standard_normal(self, size=None):
        if size is None:
            self.k += 1
            return math.sqrt(2) * math.sin(1.3 * self.k + 0.4)
        shape = (size,) if isinstance(size, int) else tuple(size)
        count = int(np.prod(shape))
        k = self.k + 1 + np.arange(count)
        self.k += count
        return (math.sqrt(2) * np.sin(1.3 * k + 0.4)).reshape(shape)


class _ReplayedNumpy:
    """NumPy as the live modal test's module sees it, its generators `_KeyedReplay`s."""

    def __init__(self) -> None:
        self.random = types.SimpleNamespace(default_rng=_KeyedReplay)

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


class _AppRng:
    """NumPy's generator replaced by the egui app's own (`practice::Rng`: xoshiro256** seeded through splitmix64,
    Box–Muller normals, one of each pair), keyed as OMA's run keys it (`live_oma::OwnDraws`): an integer seed, or
    [seed, marks] for seed ^ (marks + 1)·φ₆₄. The Rust then runs the app's own draws (`LiveOma::new`)."""

    def __init__(self, key) -> None:
        seed = int(key) if not isinstance(key, (list, tuple)) else int(key[0]) ^ (((int(key[1]) + 1) * _GOLDEN) & _MASK)
        z, state = seed & _MASK, []
        for _ in range(4):
            z = (z + _GOLDEN) & _MASK
            x = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
            x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
            state.append(x ^ (x >> 31))
        self.s = state

    def _next(self) -> int:
        s = self.s
        rot = lambda v, k: ((v << k) | (v >> (64 - k))) & _MASK  # noqa: E731
        out = (rot((s[1] * 5) & _MASK, 7) * 9) & _MASK
        t = (s[1] << 17) & _MASK
        s[2] ^= s[0]
        s[3] ^= s[1]
        s[1] ^= s[2]
        s[0] ^= s[3]
        s[2] ^= t
        s[3] = rot(s[3], 45)
        return out

    def _uniform(self) -> float:
        return (self._next() >> 11) * (1.0 / (1 << 53))

    def _normal(self) -> float:
        r = math.sqrt(-2.0 * math.log(1.0 - self._uniform()))
        return r * math.cos(math.tau * self._uniform())

    def standard_normal(self, size=None):
        if size is None:
            return self._normal()
        shape = (size,) if isinstance(size, int) else tuple(size)
        return np.array([self._normal() for _ in range(int(np.prod(shape)))]).reshape(shape)

    def normal(self, loc=0.0, scale=1.0, size=None):
        """loc + scale·z, a draw at a time (`practice::Rng::normal`)."""
        z = self.standard_normal(size)
        return loc + scale * z


class _AppNumpy:
    """NumPy as OMA's run sees it, its generators `_AppRng`s."""

    def __init__(self) -> None:
        self.random = types.SimpleNamespace(default_rng=_AppRng)

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


MODAL_FRAME = 1 / 60


def _modal_scripts() -> dict:
    """The live modal test's scripts: (chain, test, processing, actions); an action ("run", s), ("hit",),
    ("system", chain), ("measurement", test) or ("processing", processing)."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core.measurement import Estimator, Processing, Window
    from vib_tutorial.view_models.live_modal_test import Exciter, Measurement

    chain = ChainSystem(np.array([1.0, 1.5, 2.0]), np.full(3, 4000.0), np.full(3, 20.0))
    heavier = ChainSystem(np.array([1.0, 2.5, 2.0]), np.full(3, 4000.0), np.full(3, 20.0))
    rough = ChainSystem(np.array([1.0, 1.5, 2.0]), np.full(3, 4000.0), np.full(3, 20.0), np.array([0.0, 2.0, 0.0]), 1.3)
    hammer = Measurement(sensors=(0, 2), block=256, averages=3)
    noisy = Processing(window=Window.FORCE_EXPONENTIAL, estimator=Estimator.H2, force_noise=0.02, response_noise=0.05)
    return {
        "hammer": (
            chain,
            hammer,
            Processing(),
            [("run", 7.0), ("hit",), ("run", 13.0), ("processing", noisy), ("run", 0.5)],
        ),
        "random": (
            chain,
            Measurement(exciter=Exciter.RANDOM, block=256, averages=2, at=1),
            Processing(window=Window.HANN),
            [("run", 9.0), ("system", heavier), ("run", 16.0)],
        ),
        "burst, friction": (
            rough,
            Measurement(exciter=Exciter.BURST, block=256, averages=2, burst=0.4, sensors=(1,)),
            Processing(window=Window.RECTANGULAR),
            [
                ("run", 6.0),
                ("measurement", Measurement(exciter=Exciter.BURST, block=256, averages=2, sensors=(1, 2))),
                ("run", 10.0),
            ],
        ),
    }


def _modal_state(live) -> dict:
    """What a script's checkpoint keeps: the clock, state, blocks, record's tail, estimate and the exact FRF."""
    e = live.estimate()
    n = live.record.size
    out = {
        "t": live.t,
        "fs": live.fs,
        "per": live.per,
        "z": live.z,
        "accel": live.accel,
        "force": live.force,
        "blocks": [{"f": b[0], "x": b[1]} for b in live.blocks],
        "rejected": live.rejected,
        "filled": live.filled(),
        "filling": live.filling(),
        "edits": list(live.edits),
        "record_t": live.record.t[max(0, n - 40) : n],
        "record": live.record.y[max(0, n - 40) : n],
        "lines": live.lines_across(),
    }
    if e is not None:
        out["estimate"] = {
            "freqs": e.freqs,
            "H": _complex(e.H),
            "coherence": e.coherence,
            "f": e.f,
            "x": e.x,
            "window": e.response_window,
            "count": e.count,
        }
        out["truth"] = _complex(live.truth(e.freqs[1::5]))
    return out


def live_modal_test() -> dict:
    """`view_models/live_modal_test.py` (on `core/measurement.py`): the Virtual modal test's live run, by three
    scripts (`_modal_scripts`: a hammer with a blow inside a block, its processing changed after; continuous random
    with a heavier mass as it runs; burst random on a chain with friction, its sensors changed), the run's NumPy
    draws replayed (`_KeyedReplay`); and the measurement's helpers: the windows, the impact's spectrum, the settling
    time, the receptance's forms and the added noise."""
    from vib_tutorial.core import measurement as me
    from vib_tutorial.core.modal import modal_analysis
    from vib_tutorial.view_models import live_modal_test as lm

    cases: dict[str, Any] = {}
    lm.np = _ReplayedNumpy()  # type: ignore[assignment]
    try:
        for name, (chain, test, processing, actions) in _modal_scripts().items():
            live = lm.LiveModalTest(chain, test, processing, seed=3)
            checkpoints = []
            for action in actions:
                kind = action[0]
                if kind == "run":
                    for _ in range(round(action[1] / MODAL_FRAME)):
                        live.advance(MODAL_FRAME)
                    checkpoints.append(_modal_state(live))
                elif kind == "hit":
                    live.hit()
                elif kind == "system":
                    live.set_system(action[1])
                elif kind == "measurement":
                    live.set_measurement(action[1])
                else:
                    live.set_processing(action[1])
            cases[name] = {
                "inputs": {
                    "chain": chain,
                    "test": test,
                    "processing": processing,
                    "actions": [list(a) for a in actions],
                    "frame": MODAL_FRAME,
                },
                "outputs": {"checkpoints": checkpoints},
            }
    finally:
        lm.np = np
    settings = me.MeasurementSettings(fs=52.0, block=64, tip_width=0.05)
    freqs = np.array([0.0, 1.0, 7.5, 10.0, 15.0, 30.0, 45.0])
    system = _modal_scripts()["hammer"][0]
    f = np.linspace(-1.0, 3.0, 9)
    x = np.column_stack([np.sin(np.arange(9.0)), np.cos(np.arange(9.0))])
    rng = _KeyedReplay(0)
    nf, nx = rng.standard_normal(9), rng.standard_normal((9, 2))
    cases["helpers"] = {
        "inputs": {"settings": settings, "freqs": freqs, "chain": system, "f": f, "x": x, "nf": nf, "nx": nx},
        "outputs": {
            "windows": {
                w.name: list(me.block_windows(settings, me.Processing(window=w, exp_end=0.1))) for w in me.Window
            },
            "impact": me.impact_spectrum(0.05, np.array([0.0, 5.0, 10.0, 15.0, 30.0, 50.0])),
            "settle": me.settle_time(modal_analysis(system)),
            "transfer": _complex(me.transfer(system, 1j * 2 * np.pi * freqs, 1)),
            "accelerance": _complex(
                me.from_receptance(freqs, me.transfer(system, 1j * 2 * np.pi * freqs, 1), me.Response.ACCELERATION)
            ),
            "back": _complex(
                me.to_receptance(
                    freqs[1:], me.transfer(system, 1j * 2 * np.pi * freqs[1:], 1) * 3.0, me.Response.ACCELERATION
                )
            ),
            "noise": list(me.add_noise(f, x, nf, nx, me.Processing(force_noise=0.1, response_noise=0.2))),
            "rate": lm.sample_rate(modal_analysis(system)),
            "steps": [lm.steps_a_sample(52.0, lm.Measurement(tip=tip)) for tip in (0.05, 0.01, 0.002)],
        },
    }
    return {"about": "the Virtual modal test's live run (view_models/live_modal_test.py)", "cases": plain(cases)}


MODAL_EARLY_S = 3.0  # s: the panels read early, before the averages are in
MODAL_CHUNK_S = 1.0  # s: the run's advances to the end


def _modal_cases() -> dict:
    """The Virtual modal test's opening state and trials, each on its chain (the uniform chain where it follows
    the page's), a block no longer than 512 and three averages at most so each runs to the end quickly; LSCF to
    order 20 at most (past it, its least squares are ill-conditioned enough that the poles move with the machine's
    BLAS: found 2026-12-24 by running these cases under Nehalem's and Prescott's kernels), 0.1 % noise on the
    response at least."""
    from vib_tutorial.course import modal_test_trials as mt
    from vib_tutorial.view_models.modal_test import ModalTestState

    states = {"opening": ModalTestState("", ""), **{t.name: replace(t, predict=None) for t in mt.TRIALS}}
    return {
        name: replace(
            state,
            block=min(state.block, 512),
            order=min(state.order, 20),
            averages=min(state.averages, 3),
            response_noise=max(state.response_noise, 0.1),
        )
        for name, state in states.items()
    }


def _oma_record(n: int, samples: int, fs: float, seed: int, sine: tuple[int, float, float] | None) -> np.ndarray:
    """A uniform chain's displacements under white forces on every mass (zero-order hold, exact), sampled at fs:
    (samples, n); with `sine` = (mass, Hz, N) a machine's harmonic on one mass too."""
    import scipy.linalg

    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core.model import state_space

    A, B = state_space(ChainSystem.uniform(n))
    h = 1.0 / fs
    big = np.zeros((3 * n, 3 * n))
    big[: 2 * n, : 2 * n] = A * h
    big[: 2 * n, 2 * n :] = B * h
    E = scipy.linalg.expm(big)
    Ad, Bd = E[: 2 * n, : 2 * n], E[: 2 * n, 2 * n :]
    f = np.random.default_rng(seed).standard_normal((samples, n))
    if sine is not None:
        mass, hz, amp = sine
        f[:, mass] += amp * np.sin(2 * np.pi * hz * np.arange(samples) * h)
    z = np.zeros(2 * n)
    out = np.empty((samples, n))
    for k in range(samples):
        out[k] = z[:n]
        z = Ad @ z + Bd @ f[k]
    return out


def oma() -> dict:
    """`core/oma.py` on records written here (stored with the fixture): Welch's cross-spectra, FDD's singular values
    and its peaks, EFDD's modes (the bell, the autocorrelation, the extremes and crossings fitted, fₙ and ζ), each
    mode's kurtosis and whether it's a harmonic, and SSI-cov's stabilization (poles, status) with the poles picked and
    their shapes. Shapes are turned real at their largest entry; SSI's order is kept low, where its poles don't move
    with the BLAS."""
    from vib_tutorial.core import oma as om
    from vib_tutorial.core.identification import auto_select

    cases = []
    for name, n, samples, fs, block, sine in (
        ("chain", 3, 6000, 20.0, 512, None),
        ("harmonic", 3, 6000, 20.0, 512, (1, 2.4, 30.0)),
        ("four", 4, 4000, 16.0, 256, None),
    ):
        y = _oma_record(n, samples, fs, 7 + n, sine)
        sp = om.cross_spectra(y, fs, block)
        result = om.fdd(sp)
        band = (0.0, 0.4 * fs)
        peaks = om.pick_peaks(result, band, n + 1)
        modes = om.identify(result, peaks)
        kurt = om.harmonic_flags(y, fs, result, modes)
        ssi = om.ssi_cov(y, fs, 10, 20, band)
        picked = auto_select(ssi)
        found = om.ssi_modes(ssi, picked)
        lines = sp.freqs.size
        cases.append(
            {
                "name": name,
                "fs": fs,
                "block": block,
                "y": y.tolist(),
                "freqs": sp.freqs.tolist(),
                "blocks": sp.blocks,
                "G_diag": np.real(np.einsum("kii->ki", sp.G)).tolist(),
                "G_01": _joint(sp.G[:, 0, 1]),
                "s": result.s.tolist(),
                "first": [_joint(om.real_shape(result.first[k])) for k in range(0, lines, 16)],
                "peaks": peaks,
                "modes": [
                    {
                        "line": m.line,
                        "peak_hz": m.peak_hz,
                        "shape": _joint(m.shape),
                        "bell": np.flatnonzero(m.bell).tolist(),
                        "fn_hz": m.fn_hz,
                        "zeta": m.zeta,
                        "correlation": m.correlation[:200].tolist(),
                        "extremes": m.extremes.tolist(),
                        "crossings": m.crossings.tolist(),
                    }
                    for m in modes
                ],
                "kurtosis": kurt,
                "harmonics": om.harmonics([m.zeta for m in modes], kurt),
                "ssi_orders": ssi.orders,
                "ssi_poles": [_joint(p) for p in ssi.poles],
                "ssi_status": [[s.name for s in st] for st in ssi.status],
                "picked": [list(p) for p in picked],
                "ssi_modes": [{"pole": _joint(m.pole), "shape": _joint(m.shape)} for m in found],
            }
        )
    return {"cases": plain(cases)}


OMA_FRAME = 1 / 60


def _oma_state(live) -> dict:
    """What the OMA run's checkpoint holds: the clock, the books, the record's ends and the spectra."""
    sp = live.spectra()
    y, e = live.y, live.unit_noise
    rows = live.record.window(1.0)[1]
    out = {
        "t": live.t,
        "fs": live.fs,
        "h": live.h,
        "records": live.records,
        "edits": list(live.edits),
        "changed_at": live.changed_at,
        "settling": live.settling,
        "filled": live.filled(),
        "samples": int(y.shape[0]),
        "wanted": live.wanted,
        "blocks_wanted": live.blocks_wanted(),
        "y_head": y[:4].tolist(),
        "y_tail": y[-4:].tolist(),
        "noise_head": e[:4].tolist(),
        "noise_tail": e[-4:].tolist(),
        "measured_tail": live.measured()[-4:].tolist(),
        "record_tail": rows[-3:].tolist(),
        "z": live.z.tolist(),
        "accel": live.accel.tolist(),
        "forces": live.forces.tolist(),
        "lines_across": live.lines_across(),
    }
    if sp is not None:
        out["blocks"] = sp.blocks
        out["G_diag"] = np.real(np.einsum("kii->ki", sp.G)).tolist()
        out["G_01"] = _joint(sp.G[:, 0, -1])
    return out


def live_oma() -> dict:
    """`view_models/live_oma.py`'s run, NumPy's draws replayed (`_KeyedReplay`), in 1/60 s frames: white forces on a
    3-mass chain; low-passed forces on one mass with a machine's sine and two sensors, the chain changed (a heavier
    mass), the record made longer, the processing changed; and a chain of four from a reset, recorded again. Each
    checkpoint holds the clock, the books, the record's ends, the spectra, and the exact cross-spectra at a few lines."""
    from vib_tutorial.core import ChainSystem
    from vib_tutorial.core.oma import Colour
    from vib_tutorial.view_models import live_oma as lo

    three = ChainSystem.uniform(3)
    scripts = {
        "white": (
            three,
            lo.Ambient(duration=60.0),
            lo.OmaProcessing(block=512),
            [
                ("run", 40.0),
                ("run", 70.0),
                ("ambient", lo.Ambient(at=2, colour=Colour.LOW_PASS, sensors=(0, 1), duration=60.0)),
                ("run", 40.0),
            ],
        ),
        "machine": (
            three,
            lo.Ambient(
                at=1,
                colour=Colour.LOW_PASS,
                corner_hz=3.0,
                machine_hz=2.2,
                machine_force=2.0,
                sensors=(0, 2),
                duration=40.0,
            ),
            lo.OmaProcessing(block=256, noise=0.05),
            [
                ("run", 45.0),
                ("system", ChainSystem([1.0, 1.6, 1.0], three.stiffness, three.damping)),
                ("run", 20.0),
                (
                    "ambient",
                    lo.Ambient(
                        at=1,
                        colour=Colour.LOW_PASS,
                        corner_hz=3.0,
                        machine_hz=2.2,
                        machine_force=2.0,
                        sensors=(0, 2),
                        duration=80.0,
                    ),
                ),
                ("processing", lo.OmaProcessing(block=512, noise=0.1)),
                ("run", 30.0),
            ],
        ),
        "resized": (
            three,
            lo.Ambient(duration=30.0),
            lo.OmaProcessing(block=256),
            [("run", 5.0), ("system", ChainSystem.uniform(4)), ("run", 30.0), ("restart",), ("run", 25.0)],
        ),
    }
    cases: dict[str, Any] = {}
    lo.np = _ReplayedNumpy()  # type: ignore[assignment]
    try:
        for name, (chain, ambient, processing, actions) in scripts.items():
            live = lo.LiveOma(chain, ambient, processing, seed=5)
            checkpoints = []
            for action in actions:
                kind = action[0]
                if kind == "run":
                    for _ in range(round(action[1] / OMA_FRAME)):
                        live.advance(OMA_FRAME)
                    checkpoints.append(_oma_state(live))
                elif kind == "system":
                    live.set_system(action[1])
                elif kind == "ambient":
                    live.set_ambient(action[1])
                elif kind == "processing":
                    live.set_processing(action[1])
                else:
                    live.restart()
            freqs = np.array([0.3, 1.1, 2.5, 4.0])
            cases[name] = {
                "inputs": {"chain": chain, "ambient": ambient, "processing": processing, "actions": actions},
                "outputs": {
                    "checkpoints": checkpoints,
                    "truth_at": freqs.tolist(),
                    "truth": [_joint(g.ravel()) for g in live.truth(freqs)],
                },
            }
    finally:
        lo.np = np
    return {"frame": OMA_FRAME, "cases": plain(cases)}


def _joint(z) -> list:
    """Complex shapes as [re, im], one array: compared on the shapes' own scale, not on their imaginary parts' alone
    (a nearly real mode's are round-off)."""
    return [np.real(z), np.imag(z)]


def _shape_points(view) -> dict:
    """A shape's view, each curve's x and y as one array: compared on the shape's own scale, not on its imaginary
    parts' alone (a nearly real mode's are round-off)."""
    curves = {"found": view.found, "exact": view.exact, "line": view.line}
    return {k: [list(c.x), list(c.y)] for k, c in curves.items()} | {"title": view.title}


def _modal_panels(run, s, picked=None) -> dict:
    """Every panel of the modal test's run (LSCF's new poles left out: its spurious ones, moving with the BLAS)."""
    from vib_tutorial.core.identification import Stability
    from vib_tutorial.view_models import modal_test as v

    modes = v.modes_view(run, s, picked)
    stab = modes.stabilization
    return {
        "info": v.info(run),
        "chain": v.chain_view(run),
        "chain_at": v.chain_view(run, at=1.0),
        "chain_held": v.chain_view(run, hold=0.5),
        "free_body": v.free_body(run),
        "strip": v.strip(run, s),
        "block": v.block_view(run, s),
        "frf": v.frf_view(run, s, modes),
        "modes": {
            "rows": [[list(c) for c in r] for r in modes.rows],
            "macs": modes.macs,
            "found": list(modes.found),
            "exact": list(modes.exact),
            "fit": modes.fit,
            "fit_freqs": modes.fit_freqs,
            "exact_hz": list(modes.exact_hz),
            "count": modes.count,
            "note": modes.note,
            "shapes": _joint(modes.shapes),
            "exact_shapes": _joint(modes.exact_shapes),
            "stabilization": None
            if stab is None
            else {
                "points": [
                    [st.name, c, [list(i) for i in ids]] for st, c, ids in stab.points if st is not Stability.NEW
                ],
                "used": stab.used,
                "indicator": stab.indicator,
                "band": list(stab.band),
                "top": stab.top,
            },
        },
        "shapes": [_shape_points(v.shape_view(modes, k)) for k in range(1, modes.count + 2)],
        "readout": v.readout(run),
    }


def modal_test_views() -> dict:
    """`view_models/modal_test.py`: the opening state and each trial (`_modal_cases`) resolved on its chain and run
    from rest, the run's NumPy draws replayed (`_KeyedReplay`): every panel after `MODAL_EARLY_S`, and again once the
    averages are in; LSCF's poles picked by hand on the opening state's."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import live_modal_test as lm
    from vib_tutorial.view_models import modal_test as v

    cases: dict[str, Any] = {}
    lm.np = _ReplayedNumpy()  # type: ignore[assignment]
    try:
        for name, state in _modal_cases().items():
            s = v.resolve(state, state.chain() or ChainSystem.uniform())
            run = v.live(s)
            for _ in range(round(MODAL_EARLY_S / MODAL_FRAME)):
                run.advance(MODAL_FRAME)
            early = _modal_panels(run, s)
            chunks = 0
            while not run.done:
                run.advance(MODAL_CHUNK_S)
                chunks += 1
            late = _modal_panels(run, s)
            out = {"t": run.t, "chunks": chunks, "early": early, "late": late}
            if name == "opening":
                stab = v.modes_view(run, s).stabilization
                assert stab is not None, "LSCF's"
                picked = ((stab.top, float(stab.used.x[0])), (stab.top - 6, float(stab.used.x[-1])))
                out["picked"] = {"picked": [list(p) for p in picked], **_modal_panels(run, s, picked)["modes"]}
            cases[name] = {"inputs": {"state": plain(s), "frame": MODAL_FRAME}, "outputs": out}
    finally:
        lm.np = np
    return {
        "about": "the Virtual modal test's views (view_models/modal_test.py) on its live run",
        "cases": plain(cases),
    }


OMA_CHUNK_S = 5.0  # s a call to `advance`, in the views' runs
OMA_LONGEST = 300.0  # s: the views' records at most


def _oma_cases() -> dict:
    """OMA's opening state and trials, each on its chain (the uniform chain where it follows the page's), its
    record no longer than `OMA_LONGEST` and its block no longer than 1024, so each runs to the end quickly."""
    from vib_tutorial.course import oma_trials as ot
    from vib_tutorial.view_models.oma import OmaState

    states = {"opening": OmaState("", ""), **{t.name: replace(t, predict=None) for t in ot.TRIALS}}
    return {
        name: replace(state, duration=min(state.duration, OMA_LONGEST), block=min(state.block, 1024))
        for name, state in states.items()
    }


def _every(c, every: int) -> dict:
    """A long curve kept small: its length, every `every`th point and its last."""
    x, y = np.asarray(c.x), np.asarray(c.y)
    return {"n": int(x.size), "x": x[::every], "y": y[::every], "last": [x[-1], y[-1]] if x.size else []}


def _thin_strip(view) -> dict:
    return {
        "signals": [[_every(c, 37), role] for c, role in view.signals],
        "span": list(view.span),
        "marks": list(view.marks),
        "top": view.top,
        "record_from": view.record_from,
    }


def _thin_efdd(view) -> dict:
    return {
        "near": view.near,
        "bell": view.bell,
        "role": view.role,
        "correlation": _every(view.correlation, 7),
        "extremes": view.extremes,
        "envelope": _every(view.envelope, 7),
        "span": view.span,
        "note": view.note,
    }


def _oma_panels(run, peaks=None, picked=None) -> dict:
    """Every panel of OMA's run (SSI's new poles left out: its spurious ones, moving with the BLAS)."""
    from vib_tutorial.core.identification import Stability
    from vib_tutorial.view_models import oma as v

    a = v.analyze(run, peaks)
    ssi = v.ssi_fit(run, picked)
    diagram = v.ssi_view(run, a, ssi)
    stab = diagram.diagram
    modes = v.modes_view(run, a, ssi)
    return {
        "info": v.info(run),
        "chain": v.chain_view(run, 0),
        "chain_last": v.chain_view(run, run.n - 1),
        "chain_at": v.chain_view(run, 1, at=1.0),
        "free_body": [v.free_body(run, i) for i in range(run.n)],
        "strip": _thin_strip(v.strip(run)),
        "spectrum": v.spectrum_view(run, a),
        "modes": {"rows": [[list(c) for c in r] for r in modes.rows], "note": modes.note, "count": modes.count},
        "efdd": [_thin_efdd(v.efdd_view(a, k)) for k in range(1, modes.count + 2)],
        "ssi": {
            "exact": list(diagram.exact),
            "note": diagram.note,
            "poles": [list(p) for p in ssi.poles] if ssi else None,
            "diagram": None
            if stab is None
            else {
                "points": [
                    [st.name, c, [list(i) for i in ids]] for st, c, ids in stab.points if st is not Stability.NEW
                ],
                "used": stab.used,
                "indicator": stab.indicator,
                "band": list(stab.band),
                "top": stab.top,
            },
        },
        "readout": v.readout(run),
    }


def oma_views() -> dict:
    """`view_models/oma.py`: the opening state and each trial (`_oma_cases`) resolved on its chain and run from rest
    in `OMA_CHUNK_S` chunks, the run's draws the egui app's own (`_AppRng`): every panel after the first chunk, once
    two blocks are in, and once the record is in; on the opening state, peaks picked by hand (one dropped, one off a
    mode) and SSI's poles too."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import live_oma as lo
    from vib_tutorial.view_models import oma as v

    cases: dict[str, Any] = {}
    lo.np = _AppNumpy()  # type: ignore[assignment]
    try:
        for name, state in _oma_cases().items():
            s = v.resolve(state, state.chain() or ChainSystem.uniform())
            run = v.live(s)
            run.advance(OMA_CHUNK_S)
            first = _oma_panels(run)
            chunks = 1
            while (sp := run.spectra()) is None or sp.blocks < 2:
                run.advance(OMA_CHUNK_S)
                chunks += 1
            early, early_chunks = _oma_panels(run), chunks
            while not run.done:
                run.advance(OMA_CHUNK_S)
                chunks += 1
            out = {
                "first": first,
                "early_chunks": early_chunks,
                "early": early,
                "chunks": chunks,
                "t": run.t,
                "late": _oma_panels(run),
            }
            if name == "opening":
                a = v.analyze(run)
                found = [float(a.fdd.freqs[m.line]) for m in a.modes]
                peaks = (*found[1:], 0.5 * (found[0] + found[1]))
                ssi = v.ssi_fit(run)
                assert ssi is not None, "the record is in"
                picked = tuple((o, float(abs(ssi.stab.pole(o, i)) / (2 * np.pi))) for o, i in ssi.poles[1:])
                out["picked"] = {
                    "peaks": list(peaks),
                    "poles": [list(p) for p in picked],
                    **_oma_panels(run, peaks, picked),
                }
            cases[name] = {"inputs": {"state": plain(s), "chunk": OMA_CHUNK_S}, "outputs": out}
    finally:
        lo.np = np
    return {"about": "Operational modal analysis's views (view_models/oma.py) on its live run", "cases": plain(cases)}


def oma_problems() -> dict:
    """Operational modal analysis's practice problems (`course/oma_trials.PROBLEMS`)."""
    from vib_tutorial.course.oma_trials import PROBLEMS
    from vib_tutorial.view_models.oma import OmaState

    cases = _problems(PROBLEMS, lambda setup: OmaState("", "", **setup))
    return {"about": "Operational modal analysis's practice problems (course/oma_trials.PROBLEMS)", "cases": cases}


def rotor_measurements_problems() -> dict:
    """Rotor measurements' practice problems (`course/rotor_measurements_trials.PROBLEMS`)."""
    from vib_tutorial.course.rotor_measurements_trials import PROBLEMS
    from vib_tutorial.view_models.rotor_measurements import MeasureState

    cases = _problems(PROBLEMS, lambda setup: MeasureState("", "", **setup))
    return {
        "about": "Rotor measurements' practice problems (course/rotor_measurements_trials.PROBLEMS)",
        "cases": cases,
    }


def modal_test_problems() -> dict:
    """The Virtual modal test's practice problems (`course/modal_test_trials.PROBLEMS`)."""
    from vib_tutorial.course.modal_test_trials import PROBLEMS
    from vib_tutorial.view_models.modal_test import ModalTestState

    cases = _problems(PROBLEMS, lambda setup: ModalTestState("", "", **setup))
    return {"about": "the Virtual modal test's practice problems (course/modal_test_trials.PROBLEMS)", "cases": cases}


def updating_problems() -> dict:
    """Model updating's practice problems (`course/updating_trials.PROBLEMS`)."""
    from vib_tutorial.course.updating_trials import PROBLEMS
    from vib_tutorial.view_models.updating import UpdatingState

    cases = _problems(PROBLEMS, lambda setup: UpdatingState("", "", **setup))
    return {"about": "Model updating's practice problems (course/updating_trials.PROBLEMS)", "cases": cases}


# ------------------------------------------------------------------ Rotor measurements


def _tracked_signal(n: int = 1400, seed: int = 0) -> dict:
    """Two channels' readings through a ramp from 300 to 2400 rpm: each a 1X vector growing with the speed, a 2X
    component and a little hum, sampled at uneven steps (runs of equal ones, then a change), starting between marks."""
    rng = np.random.default_rng(seed)
    h = np.repeat([2e-3, 1.5e-3, 2.5e-3, 1e-3], n // 4)
    h[::97] *= 1.0 + 0.3 * rng.random(h[::97].size)
    t = np.concatenate([[0.0], np.cumsum(h)])[:n]
    omega = (300.0 + 2100.0 * t / t[-1]) * (2 * math.pi / 60)
    phase = 0.7 + np.concatenate([[0.0], np.cumsum(0.5 * np.diff(t) * (omega[1:] + omega[:-1]))])
    gain = np.array([1.0 + 2j, -0.5 + 0.8j])
    s = np.real(np.outer(np.exp(1j * phase), gain) * (1 + t[:, None]))
    s += 0.3 * np.cos(2 * phase + 0.2)[:, None] + 0.05 * np.sin(5.0 * t)[:, None]
    return {"t": t, "phase": phase, "omega": omega, "s": s}


def _chunks(n: int) -> list[tuple[int, int]]:
    """Uneven slices of n samples: a lone first sample, then 1, 7, 50, 3, 200, … ."""
    sizes, out, start = [1, 1, 7, 50, 3, 200, 13, 400], [], 0
    k = 0
    while start < n:
        stop = min(n, start + sizes[k % len(sizes)])
        out.append((start, stop))
        start, k = stop, k + 1
    return out


def rotor_measurements_model() -> dict:
    """`core/rotor_measurements.py`: the angles' labels; on the Rotor builder's opening rotor (on pedestals), a single
    mode and a single mode with no unbalance, the sensors (as they open, a pair set and a distance outboard and past
    the middle), their labels and rows, the bow's shape and load, a constant force's, the steady vectors at five
    speeds (integrated and compensated too), compatibility; the runout's readings and 1X vectors; both trackers on a
    ramped signal fed in uneven chunks; the band's width; the single mode's bearings and its constant force."""
    from vib_tutorial.core import rotor_measurements as rm
    from vib_tutorial.course.rotor_builder_trials import OPENING_ROTOR

    labels = [0.0, 45.0, -45.0, 90.0, 135.0, -180.0, 22.5, 360.0, -90.0, 12.345678]
    cases: dict[str, Any] = {"labels": {"angles": labels, "labels": [rm.angle_label(a) for a in labels]}}
    rpm = np.array([300.0, 1500.0, 2600.0, 2900.0, 4000.0])
    bow, push = rm.Bow(20e-6, 0.7), 3.0
    rotors = {
        "opening": (OPENING_ROTOR, 3600.0),
        "one mode": (rm.one_mode(3000.0, 0.02), 6000.0),
        "one mode, pushed": (rm.one_mode(3000.0, 0.02, unbalance=False), 6000.0),
    }
    for name, (rotor, top) in rotors.items():
        assembly = rm.assemble(rotor)
        chosen = rm.sensors(rotor)
        layouts = {
            "opening": chosen,
            "xy, outboard": rm.sensors(rotor, (rm.XY,), -0.05),
            "past the middle": rm.sensors(rotor, (), 5.0),
        }
        V = rm.steady_vectors(assembly, chosen, rpm, bow, push)
        compat = rm.compatibility(rotor, top)
        cases[name] = {
            "rotor": plain(rotor),
            "top": top,
            "layouts": {
                k: [
                    {"kind": s.kind.value, "bearing": s.bearing, "angle": s.angle, "z": s.z, "label": s.label}
                    for s in v
                ]
                for k, v in layouts.items()
            },
            "rows": plain(rm.rows(rotor, chosen)),
            "bow": {"size": bow.size, "angle": bow.angle},
            "push": push,
            "bow shape": plain(rm.bow_shape(rotor, bow)),
            "bow load": plain(rm.bow_load(assembly, bow)),
            "push load": plain(rm.push_load(rotor, push)),
            "rpm": plain(rpm),
            "steady": plain(V),
            "integrated": plain(rm.integrate(V, rpm)),
            "compensated": plain(rm.compensate(V, V[0])),
            "compatibility": {
                "error": compat.error,
                "bearings": compat.bearings,
                "criticals": [c.rpm for c in compat.criticals],
                "onset": compat.onset,
                "slow roll": compat.slow_roll,
                "ok": compat.ok,
            },
        }
    rotor = OPENING_ROTOR
    runout = rm.Runout(10e-6, 0.4, 5e-6)
    probes = [s for s in rm.sensors(rotor) if s.kind is rm.Kind.PROBE][:2] + [rm.sensors(rotor)[-1]]
    betas = np.linspace(-4.0, 7.0, 23)
    phis = np.array([0.0, 0.4, 1.9, 3.3, 6.0])
    cases["runout"] = {
        "runout": {"size": runout.size, "angle": runout.angle, "scratch": runout.scratch},
        "betas": plain(betas),
        "readings": plain(runout.reading(betas)),
        "sensors": [{"kind": s.kind.value, "bearing": s.bearing, "angle": s.angle, "z": s.z} for s in probes],
        "phis": plain(phis),
        "at": [plain(runout.at(s, phis)) for s in probes],
        "vectors": [plain(runout.vector(s)) for s in probes],
    }
    sig = _tracked_signal()
    chunks = _chunks(sig["t"].size)
    revs = rm.Revolutions(2)
    found = []
    for a, b in chunks:
        found += revs.feed(sig["phase"][a:b], sig["omega"][a:b], sig["s"][a:b])
    start = np.array([1.0 + 2j, -0.5 + 0.8j])
    band = rm.BandFilter(0.5, start, sig["omega"][0], sig["phase"][0])
    read = []
    for a, b in chunks:
        read += band.feed(sig["t"][a:b], sig["phase"][a:b], sig["omega"][a:b], sig["s"][a:b])
    cases["tracking"] = {
        "signal": plain(sig),
        "chunks": chunks,
        "revolutions": {"speeds": [w for w, _ in found], "vectors": plain(np.array([v for _, v in found]))},
        "band": {
            "settling": 0.5,
            "start": plain(start),
            "tau": band.tau,
            "bandwidth": band.bandwidth,
            "speeds": [w for w, _ in read],
            "vectors": plain(np.array([v for _, v in read])),
        },
        "band width": rm.band_width(0.5),
    }
    one = rotors["one mode"][0]
    cases["single mode"] = {
        "bearings": [[b.kxx, b.cxx] for b in one.bearings],
        "unbalance": one.discs[0].unbalance,
        "push size": rm.push_size(one, 0.02),
    }
    return {
        "about": "the Rotor measurements model (core/rotor_measurements.py): sensors, rows, the bow and the loads, "
        "steady vectors, compatibility, the runout, both trackers, the single mode",
        "cases": cases,
    }


def _found(found) -> list[dict]:
    return [{"rpm": f.rpm, "zeta": f.zeta, "shape": plain(np.asarray(f.shape)), "sensor": f.sensor} for f in found]


def _speed_fit(fit) -> dict:
    inputs = fit.inputs
    return {
        "found": _found(fit.found),
        "notes": list(fit.notes),
        "chosen": [list(c) for c in fit.chosen],
        "spans": list(fit.spans),
        "damped": list(fit.damped),
        "curve": None if fit.curve is None else {"rpm": plain(fit.curve[0]), "vectors": plain(fit.curve[1])},
        "orders": None if fit.stabilization is None else list(fit.stabilization.orders),
        "inputs": None
        if inputs is None
        else {
            "peak": inputs.peak,
            "half": list(inputs.half),
            "steep": inputs.steep,
            "window": inputs.window,
            "points": None if inputs.points is None else plain(inputs.points),
            "resonance": None if inputs.resonance is None else plain(inputs.resonance),
        },
    }


def _measured_run():
    """The Rotor measurements page's opening rotor run up at 2000 rpm/s and down at 1000 (its fast trial's ramps), the
    state it was run with and the run."""
    from vib_tutorial.course.rotor_measurements_trials import OPENING_ROTOR, SPLIT_TOP
    from vib_tutorial.view_models import rotor_measurements as v

    state = v.MeasureState("", "").with_(accel=2000.0, decel=1000.0)
    run = v.live(state, OPENING_ROTOR, SPLIT_TOP)
    assert run is not None
    while not run.finished:
        run.advance(5.0)
    return state, run


def _prepared_plain(p) -> dict:
    return {"rpm": plain(p.rpm), "vectors": plain(p.vectors), "weight": p.weight.name}


def rotor_fits() -> dict:
    """`core/rotor_fits.py`: `prepare` on a run's coast-down (raw, integrated or not, compensated or not, weighted or
    not); every method on the opening rotor's steady vectors (each single-sensor one at every sensor over three
    bands; LSCF and LSRF on every sensor, LSCF on one, LSCF on the picks), `compare`, the MAC against speed, on a
    grid, the AutoMAC and each found shape's MAC; and the single-sensor methods on a fast run-up. On the steady
    vectors every order finds the same poles to round-off, so LSCF and LSRF without picks keep only how many poles
    they chose and modes they found (any rounding of what they found flips a digit on some machine), each checked with
    picks, as are the comparison and the shapes' MACs; no LSCF keeps its shapes (LSFD's residues move 1e-6 with the BLAS,
    and `identification`'s fixture checks them); the circle fits keep their points, not the circle drawn through them
    (near-flat arcs': it moves 1e-5 with the BLAS). Not LSCF on the
    run: its poles wander between orders, and which columns hold turns on the vectors' last digits (the module's
    docstring), so the fixture's ten digits alone change what it finds."""
    from vib_tutorial.core import rotor_fits as rf
    from vib_tutorial.core import rotor_measurements as rm
    from vib_tutorial.course.rotor_measurements_trials import OPENING_ROTOR
    from vib_tutorial.view_models import rotor_measurements as v
    from vib_tutorial.view_models.live_measurement import Stage

    cases: dict[str, Any] = {}
    state, run = _measured_run()
    sensors = run.sensors
    sensor_plain = [{"kind": x.kind.value, "bearing": x.bearing, "angle": x.angle, "z": x.z} for x in sensors]
    rpm, vectors = run.leg(Stage.DOWN).arrays()
    slow = run.slow_roll
    prepares = {}
    for integrated in (True, False):
        for compensated in (True, False):
            for weight in rf.Weight:
                name = (
                    f"{'integrated' if integrated else 'raw'}, {'compensated' if compensated else 'not'}, {weight.name}"
                )
                p = rf.prepare(rpm, vectors, sensors, slow if compensated else None, run.slow, integrated, weight)
                prepares[name] = {
                    "integrated": integrated,
                    "compensated": compensated,
                    "weight": weight.name,
                    "out": _prepared_plain(p),
                }
    cases["prepare"] = {
        "sensors": sensor_plain,
        "rpm": plain(rpm),
        "vectors": plain(vectors),
        "slow roll": plain(slow),
        "slow rpm": run.slow,
        "cases": prepares,
    }

    assembly = rm.assemble(OPENING_ROTOR)
    chosen = rm.sensors(OPENING_ROTOR)
    srpm = np.linspace(300.0, 6000.0, 400)
    steady = rf.prepare(srpm, rm.steady_vectors(assembly, chosen, srpm, rm.Bow()), chosen)
    criticals = rm.compatibility(OPENING_ROTOR, 6000.0).criticals
    bands = [(2400.0, 3100.0), (2750.0, 3100.0), (3600.0, 4800.0)]
    singles = {}
    for method in rf.SINGLE:
        for lo, hi in bands:
            for k in range(len(chosen)):
                singles[f"{method.name} {lo:g}-{hi:g} {k}"] = {
                    "method": method.name,
                    "band": [lo, hi],
                    "sensor": k,
                    "fit": _speed_fit(rf.fit(steady, method, [k], lo, hi)),
                }
    every = list(range(len(chosen)))
    lscf = rf.fit(steady, rf.Method.LSCF, every, 2300.0, 4800.0, [(10, 0), (10, 2)])
    poles = {
        "LSCF every": {"method": "LSCF", "sensors": every, "band": [2300.0, 4800.0], "picks": None},
        "LSRF every": {"method": "LSRF", "sensors": every, "band": [2300.0, 4800.0], "picks": None},
        "LSCF one": {"method": "LSCF", "sensors": [1], "band": [2400.0, 3100.0], "picks": None},
        # picked where the diagram holds just the modes: past order 13 it holds computational poles too, which come
        # and go with round-off, and a pick is an index into its order's poles
        "LSCF picks": {"method": "LSCF", "sensors": every, "band": [2300.0, 4800.0], "picks": [[10, 0], [10, 2]]},
        # LSRF's poles on exact data move 1e-5 with the BLAS at every order but the lowest, an underfit one
        "LSRF picks": {"method": "LSRF", "sensors": every, "band": [2300.0, 3100.0], "picks": [[2, 0]]},
    }
    for case in poles.values():
        picks = None if case["picks"] is None else [tuple(x) for x in case["picks"]]
        fit = rf.fit(steady, rf.Method[case["method"]], case["sensors"], *case["band"], picks)
        case["fit"] = _speed_fit(fit)
        if picks is None:  # each order finds the steady vectors' poles to round-off: which is picked is the BLAS's
            case["fit"]["found"] = len(fit.found)
            case["fit"]["chosen"], case["fit"]["spans"], case["fit"]["damped"] = len(fit.chosen), None, None
            case["fit"]["curve"] = None
        else:
            for f in case["fit"][
                "found"
            ]:  # LSFD's residues move 1e-6 with the BLAS (`identification`'s own are checked)
                f["shape"] = None
    comparison = rf.compare(lscf.found, criticals, 2300.0, 4800.0)
    some = rf.Prepared(steady.rpm[::20], steady.vectors[::20], steady.weight)
    by_speed = rf.mac_by_speed(assembly, chosen, some)
    speeds = rf.grid_speeds(3600.0, [c.rpm for c in criticals])
    grid = rf.exact_grid(assembly, chosen, speeds, rf.MAC_BRANCHES)
    in_run = rf.Prepared(steady.rpm[40:200:3], steady.vectors[40:200:3], steady.weight)
    on_grid = rf.mac_on_grid(grid, in_run, [0, 1, 4, 5])
    cases["steady"] = {
        "prepared": _prepared_plain(steady),
        "criticals": [{"rpm": c.rpm, "whirl": c.whirl, "zeta": c.zeta, "branch": c.branch} for c in criticals],
        "singles": singles,
        "poles": poles,
        "compare": [
            {"critical": c.critical.rpm, "found": None if c.found is None else c.found.rpm} for c in comparison
        ],
        "mac by speed": {
            "every": 20,
            "mac": plain(by_speed.mac),
            "hz": plain(by_speed.hz),
            "whirl": plain(by_speed.whirl),
        },
        "grid": {"top": 3600.0, "speeds": plain(speeds), "hz": plain(grid.hz), "whirl": plain(grid.whirl)},
        "on grid": {
            "slice": [40, 200, 3],
            "use": [0, 1, 4, 5],
            "rpm": plain(on_grid.rpm),
            "mac": plain(on_grid.mac),
        },
        "auto mac": {"use": every, "mac": plain(rf.auto_mac(assembly, chosen, list(criticals), every))},
        "shape mac": [plain(rf.shape_mac(assembly, chosen, f)) for f in lscf.found],
    }

    up = v.prepared(run, state, Stage.UP)
    band = (2400.0, 3100.0)
    cases["run"] = {
        "prepared": _prepared_plain(up),
        "band": list(band),
        "singles": {
            f"{m.name} {k}": {"method": m.name, "sensor": k, "fit": _speed_fit(rf.fit(up, m, [k], *band))}
            for m in rf.SINGLE
            for k in range(4)
        },
    }
    return {
        "about": "the Rotor measurements fits (core/rotor_fits.py): prepare, every method, compare and the MACs, on the "
        "opening rotor's steady vectors and a fast run",
        "cases": plain(cases),
    }


def _swept_fit(fit) -> dict:
    return {
        "found": _found(fit.found),
        "misfit": fit.misfit,
        "notes": list(fit.notes),
        "curves": [{"rpm": plain(r), "vectors": plain(c)} for r, c in fit.curves],
        "alone": [_swept_fit(a) for a in fit.alone],
        "steady": None if fit.steady is None else {"rpm": plain(fit.steady[0]), "vectors": plain(fit.steady[1])},
    }


def _measurement_cases() -> dict:
    """The live measurement runs: (rotor, top rpm, slow rpm, setup)."""
    from vib_tutorial.core import rotor_measurements as rm
    from vib_tutorial.course.rotor_measurements_trials import OPENING_ROTOR
    from vib_tutorial.view_models.live_measurement import Setup

    single = rm.one_mode(3000.0, 0.03, unbalance=False)
    return {
        "opening, fast": (OPENING_ROTOR, 6000.0, 300.0, Setup(accel=2000.0, decel=1000.0, seed=1)),
        "bowed, runout, quiet": (
            OPENING_ROTOR,
            5000.0,
            250.0,
            Setup(
                angles=(rm.XY, (-30.0, 60.0)),
                distance=0.1,
                bow=rm.Bow(10e-6, 1.0),
                runout=rm.Runout(4e-6, 0.5, 2e-6),
                probe_noise=0.0,
                velocity_noise=0.0,
                settling=0.5,
                accel=3000.0,
                decel=3000.0,
            ),
        ),
        "single mode, pushed": (
            single,
            6000.0,
            300.0,
            Setup(push=rm.push_size(single, 0.03), accel=2500.0, decel=2500.0, seed=7),
        ),
    }


def _setup_plain(s) -> dict:
    return {
        "angles": [list(a) for a in s.angles],
        "distance": s.distance,
        "bow": {"size": s.bow.size, "angle": s.bow.angle},
        "push": s.push,
        "runout": {"size": s.runout.size, "angle": s.runout.angle, "scratch": s.runout.scratch},
        "probe_noise": s.probe_noise,
        "velocity_noise": s.velocity_noise,
        "settling": s.settling,
        "accel": s.accel,
        "decel": s.decel,
        "seed": s.seed,
    }


MEASUREMENT_ADVANCE = 0.75  # s a call


def rotor_measurements_live() -> dict:
    """`view_models/live_measurement.py`'s run, whole: from slow roll up to the top speed and down, then on at slow
    roll, `MEASUREMENT_ADVANCE` s a call (the steps and the stage after each); every leg's speeds and both trackers'
    vectors, the slow-roll vector, the raw readings' first, middle and last rows and the record's last. The noise is
    the egui app's generator's (`_AppRng`), so the Rust draws its own."""
    from vib_tutorial.view_models import live_measurement as lm

    cases: dict[str, Any] = {}
    lm.np = _AppNumpy()  # type: ignore[assignment]
    try:
        for name, (rotor, top, slow, setup) in _measurement_cases().items():
            run = lm.LiveMeasurement(rotor, top, slow, setup)
            steps, stages = [], []
            done_calls = 0
            while done_calls < 2:
                steps.append(run.advance(MEASUREMENT_ADVANCE))
                stages.append(run.stage.name)
                done_calls += run.finished
            raw, record = run.raw, run.record
            n = raw.size
            cases[name] = plain(
                {
                    "inputs": {"rotor": plain(rotor), "top": top, "slow": slow, "setup": _setup_plain(setup)},
                    "sensors": [x.label for x in run.sensors],
                    "steps": steps,
                    "stages": stages,
                    "t": run.t,
                    "rpm": run.omega / lm.RPM,
                    "legs": [
                        {
                            "stage": g.stage.name,
                            "rate": g.rate,
                            "dft rpm": np.array(g.dft_rpm),
                            "dft": np.array(g.dft).reshape(len(g.dft_rpm), -1),
                            "band rpm": np.array(g.band_rpm),
                            "band": np.array(g.band).reshape(len(g.band_rpm), -1),
                        }
                        for g in run.legs
                    ],
                    "slow roll": run.slow_roll,
                    "raw": {
                        "length": n,
                        "rows": [n // 2, n - 1],
                        "t": np.array([raw.t[0], raw.t[n // 2], raw.t[n - 1]]),
                        "first": raw.y[0],
                        "middle": raw.y[n // 2],
                        "last": raw.y[n - 1],
                    },
                    "record last": record.y[record.size - 1],
                }
            )
    finally:
        lm.np = np  # type: ignore[assignment]
    return {"about": "the Rotor measurements page's live run (view_models/live_measurement.py), whole", "cases": cases}


MEASURE_SECONDS = 8.0  # s a views case runs, at most
MEASURE_EVERY = 7  # the waves' samples kept: every this many


def _measure_cases() -> dict:
    """The Rotor measurements views' cases: the opening, every trial and one compensated, its velocities as measured,
    on custom angles."""
    from vib_tutorial.course.rotor_measurements_trials import TRIALS
    from vib_tutorial.view_models import rotor_measurements as v

    cases = {"opening": v.MeasureState("", "", system=v.System.SINGLE)}
    cases |= {t.name: t for t in TRIALS}
    bowed = next(t for t in TRIALS if t.name == "A bowed shaft")
    cases["compensated, as measured, custom"] = bowed.with_(
        compensate=True,
        integrate=False,
        layout=v.Layout.CUSTOM,
        angles=((-30.0, 60.0),),
        checked=(0, 4, 5),
        sensor=4,
        tracking=v.Tracking.BAND,
        legs=v.Legs.UP,
    )
    return cases


def _measure_snapshot(run, state, whole: bool) -> dict:
    """What the page shows of the run now: the readout, the end view now and scrubbed, the waves (every
    `MEASURE_EVERY`th sample), the band; `whole`: Bode and polar too, each Bode curve's lag at the plot's cut."""
    from vib_tutorial.view_models import rotor_measurements as v

    bearing = v.shown_bearing(run, state)

    def end(e) -> dict:
        return {
            "probes": list(e.probes),
            "labels": list(e.labels),
            "orbit": plain(e.orbit),
            "reach": e.reach,
            "mark": e.mark,
            "heavy": e.heavy,
            "bow": e.bow,
            "pedestal": e.pedestal,
            "title": e.title,
            "high": e.high,
        }

    w = v.waves(run, bearing, 0.5)
    out = {
        "t": run.t,
        "readout": v.readout(run, state),
        "end": end(v.end_view(run, bearing)),
        "scrubbed": end(v.end_view(run, bearing, run.t - 0.4, 1.0)),
        "waves": {
            "length": int(w.t.size),
            "t": plain(w.t[::MEASURE_EVERY]),
            "unit": v.waves_unit(w),
            "ticks": plain(w.ticks),
            "traces": [
                {"label": x.label, "role": x.role, "unit": x.unit, "values": plain(x.values[::MEASURE_EVERY])}
                for x in w.traces
            ],
        },
        "band": list(v.band(run, state)),
    }
    if whole:

        def curves(cs) -> list:
            return [
                {"label": c.label, "role": c.role, "dashed": c.dashed, "steady": c.steady, "rpm": plain(c.rpm),
                 "values": plain(c.values)}
                for c in cs
            ]  # fmt: skip

        b = v.bode(run, state)
        cut = v.lag_cut([c.values for c in b.curves])
        p = v.polar(run, state)
        g = p.grid
        out |= {
            "bode": {"curves": curves(b.curves), "unit": b.unit, "note": b.note},
            "cut": cut,
            "lags": [plain(v.lag(c.values, cut)) for c in b.curves],
            "polar": {
                "curves": curves(p.curves),
                "label": p.label,
                "unit": p.unit,
                "grid": None
                if g is None
                else {
                    "rings": list(g.rings),
                    "ring_labels": list(g.ring_labels),
                    "ticks": [list(t) for t in g.ticks],
                    "zeros": [list(z) for z in g.zeros],
                },
            },
        }
    return out


def rotor_measurements_views() -> dict:
    """`view_models/rotor_measurements.py`'s panels (the fit's and the MAC's aside): the opening and every trial (and
    one compensated, as measured, on custom angles), each run from slow roll on the app's own draws (`_AppRng`), to its
    end or `MEASURE_SECONDS`, half a second a call: what's shown at 1 s, and at the end with Bode and polar; the
    compatibility in words and the sensors' names. The rotor run is kept: a single mode's bearings' damping is tuned
    to an eigenvalue's real part (`one_mode`), to 1e-6 of the machine's eigensolver, which a run through the critical
    shows."""
    from vib_tutorial.course.rotor_measurements_trials import OPENING_ROTOR, SPLIT_TOP
    from vib_tutorial.view_models import live_measurement as lm
    from vib_tutorial.view_models import rotor_measurements as v

    cases: dict[str, Any] = {}
    lm.np = _AppNumpy()  # type: ignore[assignment]
    try:
        for name, state in _measure_cases().items():
            builders = state.rotor if state.rotor is not None else OPENING_ROTOR
            rotor = v.run_rotor(state, builders)
            top = v.run_top(state, state.top_rpm or SPLIT_TOP)
            run = v.live(state, rotor, top)
            assert run is not None, name
            snapshots = []
            while run.t < MEASURE_SECONDS - 1e-9 and not run.finished:
                run.advance(0.5)
                if abs(run.t - 1.0) < 0.26 and not snapshots:
                    snapshots.append(_measure_snapshot(run, state, whole=False))
            snapshots.append(_measure_snapshot(run, state, whole=True))
            cases[name] = plain(
                {
                    "state": plain(state.with_(predict=None)),
                    "rotor": plain(rotor),
                    "top": top,
                    "compatibility": v.compatibility_text(v.compatible(rotor, top)),
                    "sensors": v.sensor_names(state, rotor),
                    "snapshots": snapshots,
                }
            )
    finally:
        lm.np = np  # type: ignore[assignment]
    return {
        "about": "the Rotor measurements page's panels (view_models/rotor_measurements.py), on runs",
        "cases": cases,
    }


def _measure_fit_cases() -> dict:
    """The fit views' cases: (run, the state it's fitted under, the picks). Two runs: the "A fast run-up" trial's
    (the opening rotor to 3600 rpm, finished) and the "One mode, run up quickly" trial's (a single mode to 6000)."""
    from vib_tutorial.core import rotor_fits as rf
    from vib_tutorial.course.rotor_measurements_trials import TRIALS
    from vib_tutorial.view_models.live_measurement import Stage

    fast = next(t for t in TRIALS if t.name == "A fast run-up")
    single = next(t for t in TRIALS if t.name == "One mode, run up quickly")
    return (
        {
            "fast, half-power": ("fast", fast, None),
            "fast, phase slope": ("fast", fast.with_(method=rf.Method.PHASE_SLOPE), None),
            "fast, circle": ("fast", fast.with_(method=rf.Method.CIRCLE), None),
            "fast, circle, compensated, weighted": (
                "fast",
                fast.with_(method=rf.Method.CIRCLE, compensate=True, weight=rf.Weight.UNBALANCE),
                None,
            ),
            "single, half-power, coast-down": (
                "single",
                single.with_(method=rf.Method.HALF_POWER, legs=single.legs.DOWN),
                None,
            ),
            "single, nothing in the band": (
                "single",
                single.with_(method=rf.Method.HALF_POWER, band_lo=100.0, band_hi=900.0),
                None,
            ),
        },
        {"fast": fast, "single": single},
        Stage,
    )


def _fit_data_plain(d) -> dict:
    return {
        "legs": [{"stage": st.name, "prepared": _prepared_plain(p), "rate": rate} for st, p, rate in d.legs],
        "band": list(d.band),
        "sensors": list(d.sensors),
        "criticals": plain(list(d.criticals)),
        "settling": d.settling,
        "labels": list(d.labels),
        "angles": list(d.angles),
    }


def _fit_data_rounded(d):
    """The fit data as the fixture holds it, to ten digits: the fit runs on what the Rust reads."""
    import dataclasses

    from vib_tutorial.core import rotor_fits as rf

    def ten(a):
        a = np.asarray(a)
        if not a.size:
            return a
        with np.errstate(invalid="ignore"):  # a slow roll integrated at no speed is NaN
            return _ten(a)

    def _ten(a):
        if np.iscomplexobj(a):
            return np.vectorize(lambda z: complex(float(f"{z.real:.10g}"), float(f"{z.imag:.10g}")))(a) if a.size else a
        return np.vectorize(lambda x: float(f"{x:.10g}"))(a) if a.size else a

    legs = tuple((st, rf.Prepared(ten(p.rpm), ten(p.vectors), p.weight), rate) for st, p, rate in d.legs)
    return dataclasses.replace(d, legs=legs, band=tuple(float(f"{x:.10g}") for x in d.band))


def _curves_plain(cs) -> list:
    return [
        {"label": c.label, "role": c.role, "dashed": c.dashed, "steady": c.steady, "rpm": plain(c.rpm),
         "values": plain(c.values)}
        for c in cs
    ]  # fmt: skip


def _marks_plain(ms) -> list:
    return [{"label": m.label, "role": m.role, "dashed": m.dashed, "x": plain(m.x), "y": plain(m.y), "dots": m.dots}
            for m in ms]  # fmt: skip


def rotor_measurements_fit_views() -> dict:
    """`view_models/rotor_measurements.py`'s fit and MAC views: two runs (`_measure_fit_cases`) on the app's own draws,
    and on them `fit_data` and `fit_from` under each case's state and picks, every method, and the swept fit's
    reports in words (not its misfit steps: their count is the search's path); the MAC view on each run with every
    probe checked (the fast run's: the single mode's exact modes lie close, and their MACs move 1e-5 with the BLAS);
    the kept fit and MAC. Not LSCF, LSRF or the swept fit, which starts from LSCF's modes: on a run their poles, picked
    or not, move with the machine's BLAS (up to 240 rpm on the single mode at order 3; on the steady vectors the
    diagram by a pole or two), so `fit_from`'s branches for them are checked in Rust against its own `rotor_fits` and
    `rotor_swept_fit`, which `rotor_fits` and `rotor_swept_fit`'s fixtures check."""
    from vib_tutorial.core import worker
    from vib_tutorial.course.rotor_measurements_trials import SPLIT_TOP
    from vib_tutorial.view_models import live_measurement as lm
    from vib_tutorial.view_models import rotor_measurements as v

    cases, runs_states, Stage = _measure_fit_cases()
    runs = {}
    lm.np = _AppNumpy()  # type: ignore[assignment]
    try:
        for key, state in runs_states.items():
            rotor = v.run_rotor(state, state.rotor)
            top = v.run_top(state, state.top_rpm or SPLIT_TOP)
            run = v.live(state, rotor, top)
            assert run is not None
            while not run.finished:
                run.advance(0.5)
            runs[key] = (run, rotor)
    finally:
        lm.np = np  # type: ignore[assignment]
    out: dict[str, Any] = {
        "runs": {
            key: {"state": plain(runs_states[key].with_(predict=None)), "rotor": plain(rotor), "t": run.t}
            for key, (run, rotor) in runs.items()
        }
    }
    fits = {}
    for name, (key, state, picks) in cases.items():
        run = runs[key][0]
        data = _fit_data_rounded(v.fit_data(run, state))
        steps: list = []
        with worker.reporting(steps.append):
            fv = v.fit_from(data, state, [(Stage(leg), o, i) for leg, o, i in picks] if picks else None)
        method = fv.method
        fits[name] = plain(
            {
                "run": key,
                "state": plain(state.with_(predict=None)),
                "picks": [[Stage(leg).name, o, i] for leg, o, i in picks] if picks else None,
                "data": _fit_data_plain(data),
                "steps": [v.step_text(x) for x in steps if getattr(x, "kind", "") != "misfit"],
                "view": {
                    "sensors": list(fv.sensors),
                    "data": _curves_plain(fv.data),
                    "fits": _curves_plain(fv.fits),
                    "rows": plain(list(fv.rows)),
                    "stabilization": [
                        [x.rpm, x.order, x.status, x.zeta, Stage(x.leg).name, x.index, x.used] for x in fv.stabilization
                    ],
                    "band": list(fv.band),
                    "found": _found(fv.found),
                    "note": fv.note,
                    "misfit": fv.misfit,
                    "marks": _marks_plain(fv.marks),
                    "method": None
                    if method is None
                    else {
                        "kind": method.kind,
                        "curves": _curves_plain(method.curves),
                        "marks": _marks_plain(method.marks),
                        "grid": None if method.grid is None else {"rings": list(method.grid.rings)},
                        "title": method.title,
                    },
                    "found_names": list(fv.found_names),
                },
                "kept": None,
            }
        )
        kept = v.keep(run, state, fv, 2)
        fits[name]["kept"] = plain({"label": kept.label, "setup": kept.setup, "rows": list(kept.rows),
                                    "text": v.kept_text(kept)})  # fmt: skip
    out["fits"] = fits
    macs = {}
    for key, (run, _) in runs.items():
        if key != "fast":  # the single mode's exact modes lie close: their MACs move 1e-5 with the BLAS
            continue
        state = runs_states[key].with_(checked=tuple(range(len(run.sensors))))
        # the shapes found: half-power's on each sensor alone (LSCF's are the BLAS's, `_measure_fit_cases`)
        data = _fit_data_rounded(v.fit_data(run, state.with_(method=state.method.HALF_POWER)))
        fv = v.fit_from(data, state.with_(method=state.method.HALF_POWER))
        mv = v.mac_view(run, state, fv.found, fv.found_names)
        kept = v.keep_mac(mv, state)
        macs[key] = plain(
            {
                "found": _found(fv.found),
                "names": list(fv.found_names),
                "curves": _curves_plain(mv.curves),
                "shapes": [[n, plain(m)] for n, m in mv.shapes],
                "modes": list(mv.modes),
                "note": mv.note,
                "found_at": [list(x) for x in mv.found_at],
                "auto": None if mv.auto is None else plain(mv.auto),
                "sensors": mv.sensors,
                "kept": {"layout": kept.layout, "labels": [c.label for c in kept.curves]},
                "fit axis": v.fit_axis(state),
                "band text": v.band_text(state.settling),
            }
        )
    out["macs"] = macs
    return {
        "about": "the Rotor measurements page's fit and MAC views (view_models/rotor_measurements.py)",
        "cases": out,
    }


def rotor_swept_fit() -> dict:
    """`core/rotor_swept_fit.py` on a fast run of the opening rotor (up at 2000 rpm/s, down at 1000), read by the
    one-revolution DFT and by the band filter: `swept` on a leg and on both (each leg alone first), driven by an
    unbalance or a bow; on the steady vectors (a ramp of 0), by an unbalance and by both (on a run both's two
    forces are near collinear: SciPy's search moves 1e-5 with the BLAS); `grow` from one start, on a leg and on both; and
    what it can't fit. The steps each reports, its misfit's aside (the Python reports those on a timer)."""
    from vib_tutorial.core import rotor_fits as rf
    from vib_tutorial.core import rotor_measurements as rm
    from vib_tutorial.core import rotor_swept_fit as sf
    from vib_tutorial.core import worker
    from vib_tutorial.course.rotor_measurements_trials import OPENING_ROTOR
    from vib_tutorial.view_models import rotor_measurements as v
    from vib_tutorial.view_models.live_measurement import Stage

    state, run = _measured_run()
    band = (2400.0, 3100.0)
    legs: dict[str, list] = {}
    for tracking in (v.Tracking.DFT, v.Tracking.BAND):
        s = state.with_(tracking=tracking, weight=rf.Weight.UNBALANCE)
        legs[tracking.name] = [
            sf.SweptLeg(p.rpm, p.vectors, rate, state.settling if tracking is v.Tracking.BAND else 0.0, True)
            for stage, rate in ((Stage.UP, state.accel), (Stage.DOWN, -state.decel))
            for p in [v.prepared(run, s, stage)]
        ]
    assembly = rm.assemble(OPENING_ROTOR)
    chosen = rm.sensors(OPENING_ROTOR)
    srpm = np.linspace(2000.0, 3500.0, 150)
    steady = rf.prepare(srpm, rm.steady_vectors(assembly, chosen, srpm, rm.Bow()), chosen)
    legs["STEADY"] = [sf.SweptLeg(steady.rpm, steady.vectors, 0.0, 0.0, True)]
    exact = [c for c in rm.compatibility(OPENING_ROTOR, 3600.0).criticals if band[0] <= c.rpm <= band[1]]
    start = [[c.rpm * 1.03, 3 * c.zeta] for c in exact]
    one = [[exact[0].rpm * 1.02, 0.05]]
    four = [0, 1, 2, 3]
    runs = {
        "DFT up": ("swept", "DFT", [0], four, start, "UNBALANCE"),
        "DFT both": ("swept", "DFT", [0, 1], four, start, "UNBALANCE"),
        "band both": ("swept", "BAND", [0, 1], four, start, "UNBALANCE"),
        "DFT down, bow": ("swept", "DFT", [1], four, start, "BOW"),
        "steady, both forces": ("swept", "STEADY", [0], four, start, "BOTH"),
        "steady": ("swept", "STEADY", [0], four, start, "UNBALANCE"),
        "grow, up": ("grow", "DFT", [0], four, one, "UNBALANCE"),
        "grow, both": ("grow", "DFT", [0, 1], four, one, "UNBALANCE"),
        "too few": ("swept", "DFT", [0], four, start * 12, "UNBALANCE"),
        "no start": ("swept", "DFT", [0], four, [], "UNBALANCE"),
    }
    cases: dict[str, Any] = {
        "legs": {
            name: [
                {"rpm": plain(x.rpm), "vectors": plain(x.vectors), "rate": x.rate, "settling": x.settling}
                for x in group
            ]
            for name, group in legs.items()
        },
        "band": list(band),
    }
    for name, (how, group, which, sensors, begin, forcing) in runs.items():
        steps: list = []
        chosen_legs = [legs[group][k] for k in which]
        with worker.reporting(steps.append):
            if how == "swept":
                fit = sf.swept(chosen_legs, sensors, *band, [tuple(x) for x in begin], sf.Forcing[forcing])
            else:
                fit = sf.grow(chosen_legs, sensors, *band, [tuple(x) for x in begin], sf.Forcing[forcing])
        cases[name] = {
            "how": how,
            "legs": group,
            "which": which,
            "sensors": sensors,
            "start": begin,
            "forcing": forcing,
            "fit": _swept_fit(fit),
            "steps": [
                {"kind": x.kind, "legs": list(x.legs), "modes": plain(x.modes), "at": x.at, "why": x.why}
                for x in steps
                if x.kind != "misfit"
            ],
        }
    return {
        "about": "the Rotor measurements swept fit (core/rotor_swept_fit.py) on a fast run's legs and the steady vectors",
        "cases": plain(cases),
    }


class _HammerRng(_AppRng):
    """The batch acquisition's generators as the app's (`measurement::impact_draws`): its seed's `integers` give the
    seed back as the noise's, and record c's [noise seed, c] is keyed seed ^ (c + 1)·φ₆₄."""

    def __init__(self, key) -> None:
        super().__init__(key)
        self.key = key

    def integers(self, high) -> int:
        return int(self.key)


def _updating_chain():
    from vib_tutorial.core.model import ChainSystem

    return ChainSystem(np.array([1.0, 1.5, 2.0]), np.array([4000.0, 3000.0, 2500.0]), np.array([4.0, 3.0, 5.0]))


def model_updating() -> dict:
    """`core/model_updating.py` and what its test takes: the elliptic anti-alias filter's response (its sections are
    paired otherwise in the Rust) and the Jacobian elliptic functions under it; the batch hammer test on the app's
    draws (`_HammerRng`): its oversampling, its first and last blocks' samples, H1 at a few lines and the modes
    `hammer_modes` finds; the exact modes plus noise on the app's draws; the correlation of a wrong model with each
    test (MACs, pairs, auto-MAC, COMAC); the closed-form sensitivities; the residuals with and without shapes and
    damping; and the updating's steps, each with its θ, cost and singular values."""
    import scipy.signal

    from vib_tutorial.core import measurement as me
    from vib_tutorial.core import model_updating as mu
    from vib_tutorial.core import oma as om
    from vib_tutorial.core.modal import modal_analysis

    filters = []
    for order, rp, rs, edge, fs in (
        (8, 0.05, 90.0, 400.0, 6400.0),
        (8, 0.05, 90.0, 25.6, 409.6),
        (4, 0.5, 40.0, 30.0, 200.0),
    ):
        sos = scipy.signal.ellip(order, rp, rs, edge, fs=fs, output="sos")
        freqs = np.linspace(0.0, fs / 2, 97)
        _, h = scipy.signal.sosfreqz(sos, freqs, fs=fs)
        filters.append({"order": order, "rp": rp, "rs": rs, "edge": edge, "fs": fs, "freqs": freqs, "h": _complex(h)})
    us = [0.0, 0.3, 1.1, 2.5, 4.0]
    ms = [0.0, 1e-10, 0.2, 0.7, 0.999, 0.99999999999, 1.0]
    ellipj = [[list(scipy.special.ellipj(u, m)) for m in ms] for u in us]
    ellipkm1 = [float(scipy.special.ellipkm1(p)) for p in (1e-12, 1e-6, 0.01, 0.3, 0.9)]

    structure = _updating_chain()
    result = modal_analysis(structure)
    fs = mu.sample_rate(result)
    me.np = _AppNumpy()  # type: ignore[assignment]
    me.np.random.default_rng = _HammerRng  # type: ignore[attr-defined]
    mu.np = _AppNumpy()  # type: ignore[assignment]
    try:
        settings = me.MeasurementSettings(
            excitation=me.Excitation.IMPACT,
            input_dof=0,
            response=me.Response.DISPLACEMENT,
            fs=fs,
            block=om.HAMMER_BLOCK,
            averages=om.HAMMER_AVERAGES,
            seed=3,
        )
        acq = me.Acquisition(structure, settings, result)
        while not acq.done:
            acq.step()
        blocks = []
        for b in (0, om.HAMMER_AVERAGES - 1):
            f, x, nf, nx = acq.block(b)
            blocks.append({"b": b, "f": f[::37], "x": x[::37], "nf": nf[:8], "nx": nx[:4]})
        processing = me.Processing(window=me.Window.FORCE_EXPONENTIAL, exp_end=0.05, response_noise=om.HAMMER_NOISE)
        est = me.FrfEstimator(acq, processing).estimate()
        assert est is not None
        found, tau = om.hammer_modes(structure, result, fs, seed=3)
        hammer = {
            "fs": fs,
            "seed": 3,
            "oversample": acq.oversample,
            "settle": acq.settle,
            "blocks": blocks,
            "lines": list(range(0, est.freqs.size, 41)),
            "H": [_joint(est.H[k]) for k in range(0, est.freqs.size, 41)],
            "coherence": est.coherence[::41],
            "tau": tau,
            "modes": [{"fn_hz": m.fn_hz, "zeta": m.zeta, "shape": _joint(m.shape)} for m in found],
        }
        sensors = np.array([True, False, True])
        tests = {
            "hammer": mu.measure(structure, mu.Source.HAMMER, sensors, seed=3),
            "exact": mu.measure(structure, mu.Source.EXACT, sensors, seed=5),
        }
    finally:
        me.np = np  # type: ignore[assignment]
        mu.np = np  # type: ignore[assignment]
    wrong = mu.Errors(np.array([1.0, 1.0, 1.2]), np.array([1.0, 1.3, 1.0]), np.array([1.0, 1.0, 2.0]))
    out_tests = {}
    for name, test in tests.items():
        corr = mu.correlate(structure, wrong, test)
        full = test.with_sensors(np.ones(3, dtype=bool))
        pairs = [(p.test, p.model) for p in corr.pairs]
        params = mu.parameters(3, [mu.Kind.MASS, mu.Kind.SPRING])
        residuals = {
            "frequencies": mu.residual(structure, wrong, full, pairs, mu.Residuals(shapes=False)),
            "shapes": mu.residual(structure, wrong, full, pairs, mu.Residuals()),
            "damping": mu.residual(
                structure, wrong, full, pairs, mu.Residuals(shapes=True, damping=True, shape_weight=0.5)
            ),
        }
        updates = {}
        for label, kinds, what, reg in (
            ("springs", [mu.Kind.SPRING], mu.Residuals(shapes=False), 0.0),
            ("masses and springs", [mu.Kind.MASS, mu.Kind.SPRING], mu.Residuals(), 0.0),
            ("all, regularized", [mu.Kind.MASS, mu.Kind.SPRING, mu.Kind.DAMPER], mu.Residuals(damping=True), 0.05),
        ):
            up = mu.update(structure, wrong, full, mu.parameters(3, kinds), what, reg, iterations=6)
            updates[label] = {
                "kinds": [k.value for k in kinds],
                "shapes": what.shapes,
                "damping": what.damping,
                "regularization": reg,
                "pairs": [list(p) for p in up.pairs],
                "theta": [it.theta for it in up.history],
                "cost": [it.cost for it in up.history],
                "singular": [it.singular for it in up.history],
                "factors": up.factors(),
            }
        out_tests[name] = {
            "modes": [{"fn_hz": m.fn_hz, "zeta": m.zeta, "shape": _joint(m.shape)} for m in test.modes],
            "macs": corr.macs,
            "pairs": [
                {
                    "test": p.test,
                    "model": p.model,
                    "mac": p.mac,
                    "f_test": p.f_test,
                    "f_model": p.f_model,
                    "error": p.error,
                }
                for p in corr.pairs
            ],
            "auto_mac": corr.auto_mac,
            "comac": corr.comac,
            "full_pairs": [list(p) for p in pairs],
            "residuals": residuals,
            "updates": updates,
        }
    model = wrong.model(structure)
    params = mu.parameters(3, [mu.Kind.MASS, mu.Kind.SPRING, mu.Kind.DAMPER])
    return plain(
        {
            "filters": filters,
            "us": us,
            "ms": ms,
            "ellipj": ellipj,
            "ellipkm1": ellipkm1,
            "structure": {"m": structure.masses, "k": structure.stiffness, "c": structure.damping},
            "wrong": {"m": wrong.mass, "k": wrong.stiffness, "c": wrong.damping},
            "hammer": hammer,
            "tests": out_tests,
            "sensitivity": mu.frequency_sensitivity(model, modal_analysis(model), params),
            "pair_ties": [p.__dict__ for p in mu.pair(np.array([[0.9, 0.9], [0.9, 0.4]]), [1.0, 2.0], [1.5, 2.5])],
        }
    )


def _updating_state(live) -> dict:
    """What the live updating run's checkpoint holds: the clock, the step, the state, the marks, the record's tail, the
    phasors and the updating's history."""
    ph = live.phasors()
    rows = live.record.size
    return {
        "t": live.t,
        "h": live.h,
        "changed_at": live.changed_at,
        "edits": list(live.edits),
        "z": live.z,
        "force": live.force,
        "records": rows,
        "record_tail": live.record.y[max(0, rows - 3) : rows],
        "periods": live.drive_periods(),
        "phasors": None
        if ph is None
        else {"structure": _joint(ph.structure), "model": _joint(ph.model), "periods": ph.periods},
        "errors": {"m": live.errors.mass, "k": live.errors.stiffness, "c": live.errors.damping},
        "history": [{"theta": it.theta, "cost": it.cost, "singular": it.singular} for it in live.history],
        "params": [q.name for q in live.params],
    }


def live_updating() -> dict:
    """`view_models/live_updating.py` scripted: the structure and a wrong model under the drive at the first measured
    mode (the exact modes plus noise on the app's draws), run, a grip's change to the model, another mode driven, two
    update presses (springs, then masses and springs, regularized), another set of sensors, and a reset, the run's
    state after each."""
    from vib_tutorial.core import model_updating as mu
    from vib_tutorial.view_models import live_updating as lu

    structure = _updating_chain()
    wrong = mu.Errors(np.array([1.0, 1.0, 1.2]), np.array([1.0, 1.3, 1.0]), np.array([1.0, 1.0, 2.0]))
    mu.np = _AppNumpy()  # type: ignore[assignment]
    try:
        test = mu.measure(structure, mu.Source.EXACT, np.array([True, True, True]), seed=5)
    finally:
        mu.np = np  # type: ignore[assignment]
    live = lu.LiveUpdating(structure, wrong, test)
    steps = []

    def check(action: str) -> None:
        steps.append({"action": action, **_updating_state(live)})

    live.advance(3.0)
    check("run")
    live.set_errors(mu.Errors(np.array([1.0, 1.4, 1.2]), wrong.stiffness, wrong.damping))
    live.advance(1.5)
    check("heavier m2")
    live.set_drive(lu.Drive(mode=1, force=2.0))
    live.advance(2.0)
    check("mode 2")
    live.update_step()
    live.advance(1.0)
    check("update")
    live.set_updating(lu.Updating(kinds=(mu.Kind.MASS, mu.Kind.SPRING), regularization=0.05))
    live.update_step()
    live.update_step()
    live.advance(2.5)
    check("update twice")
    live.set_test(test.with_sensors(np.array([True, False, True])))
    live.advance(1.0)
    check("sensors")
    live.set_drive(lu.Drive(mode=7, force=1.0))
    live.advance(0.7)
    check("past the last mode")
    live.reset()
    live.advance(0.5)
    check("reset")
    return plain(
        {
            "test": [{"fn_hz": m.fn_hz, "zeta": m.zeta, "shape": _joint(m.shape)} for m in test.modes],
            "steps": steps,
        }
    )


def _updating_panels(run) -> dict:
    """Every panel of Model updating's run."""
    from vib_tutorial.view_models import updating as v

    tr = v.trace(run, 1)
    corr = v.correlation_view(run)
    sens = v.sensors_view(run)
    up = v.updating_view(run)
    return {
        "info": v.info(run),
        "chains": v.chain_views(run),
        "chains_at": v.chain_views(run, at=1.0),
        "free_body": [v.free_body(run, i) for i in range(run.n)],
        "trace": {
            "structure": _every(tr.structure, 41),
            "model": _every(tr.model, 41),
            "span": list(tr.span),
            "marks": list(tr.marks),
            "top": tr.top,
        },
        "readout": v.readout(run),
        "correlation": {
            "mac": corr.mac,
            "rows": [[list(c) for c in r] for r in corr.rows],
            # x and y in one array: the errors (%) are differences of near-equal frequencies, held to the mode
            # numbers' scale (an update's step leaves them to ~1e-8 %, moving with the BLAS)
            "errors": [corr.errors.x, corr.errors.y],
            "roles": list(corr.roles),
            "note": corr.note,
        },
        "sensors": sens,
        "updating": up,
    }


def updating_views() -> dict:
    """Model updating's state and panels (`view_models/updating.py`): the opening state and each trial resolved on the
    uniform chain, its test measured on the app's draws (`_AppRng`, `_HammerRng`), run from rest 6 s, every panel; a
    trial on the Updating tab pressed twice more and run on 2 s, every panel again; and the opening's run
    `configure`d to another model, mode and fit."""
    from vib_tutorial.core import measurement as me
    from vib_tutorial.core import model_updating as mu
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.course.updating_trials import OPENING, TRIALS
    from vib_tutorial.view_models import updating as v

    chain = ChainSystem.uniform()
    cases = []
    me.np = _AppNumpy()  # type: ignore[assignment]
    me.np.random.default_rng = _HammerRng  # type: ignore[attr-defined]
    mu.np = _AppNumpy()  # type: ignore[assignment]
    try:
        for trial in (OPENING, *TRIALS):
            s = v.resolve(trial, chain)
            run = v.live(s)
            run.advance(6.0)
            case = {
                "trial": replace(trial, predict=None),
                "resolved": replace(s, predict=None),
                "errors": s.errors(chain.n),
                "mask": v.mask(s, chain.n),
                "panels": _updating_panels(run),
            }
            if s.tab == v.TAB_UPDATING:
                run.update_step()
                run.update_step()
                run.advance(2.0)
                case["updated"] = _updating_panels(run)
            cases.append(case)
        s = v.resolve(OPENING, chain)
        run = v.live(s)
        run.advance(3.0)
        other = replace(
            s, mass_factors=(1.0, 1.25, 1.0, 1.0), mode=2, kinds=(mu.Kind.SPRING, mu.Kind.MASS), regularization=0.3
        )
        v.configure(run, other)
        run.update_step()
        run.advance(4.0)
        configured = {"state": replace(other, predict=None), "panels": _updating_panels(run)}
    finally:
        me.np = np  # type: ignore[assignment]
        mu.np = np  # type: ignore[assignment]
    return plain({"cases": cases, "configured": configured})


def test_planning() -> dict:
    """Test planning's core (`core/test_planning.py`): on four chains, each target count's shares and driving-point
    residues, every placement (EfI and EfI-DPR keeping each count, evenly spaced, two by hand) with EfI's steps and
    its quality; the ODS at a frequency between the modes, its modal parts, its spectrum, at its phase, and the
    spectrum's grid."""
    from vib_tutorial.core import test_planning as tp
    from vib_tutorial.core.model import ChainSystem

    chains = {
        "uniform": ChainSystem.uniform(),
        "six": ChainSystem.uniform(6),
        "graded": ChainSystem(np.array([1.0, 2.0, 0.5]), np.array([500.0, 300.0, 800.0]), np.array([0.5, 8.0, 0.2])),
        "eight": ChainSystem(
            np.linspace(1.0, 2.4, 8), np.linspace(900.0, 300.0, 8), np.array([2.0, 0, 0, 0, 0, 0, 0, 30.0])
        ),
    }
    cases = {}
    for name, system in chains.items():
        hz, phi = system.modes()
        n = system.n
        targets = {}
        for m in range(1, min(4, n) + 1):
            t = phi[:, :m]
            placements = []
            for method in (tp.Method.EFI, tp.Method.EFI_DPR):
                for keep in range(m, n + 1):
                    placements.append((method, keep, ()))
            for keep in range(1, n + 1):
                placements.append((tp.Method.EVEN, keep, ()))
            placements += [(tp.Method.HAND, 0, (0, n - 1)), (tp.Method.HAND, 0, tuple(range(0, n, 2)))]
            rows = []
            for method, keep, hand in placements:
                p = tp.place(t, hz[:m], method, keep, hand)
                q = tp.quality(t, p.sensors)
                rows.append(
                    {
                        "method": method.name,
                        "keep": keep,
                        "hand": list(hand),
                        "sensors": p.sensors,
                        "steps": [[s.candidates, s.score, s.dropped] for s in p.steps],
                        "final": p.final,
                        # a singular placement's information and orthogonal shapes' MACs are round-off, which moves
                        # with the machine's BLAS: kept as 0
                        "quality": {
                            "information": 0.0 if q.singular else q.information,
                            "noise": [1e300 if math.isinf(v) else v for v in q.noise],
                            "auto_mac": np.where(q.auto_mac < 1e-12, 0.0, q.auto_mac),
                            "worst": 0.0 if q.worst < 1e-12 else q.worst,
                        },
                    }
                )
            targets[str(m)] = {
                "shares": tp.shares(t),
                "dpr": tp.driving_point_residue(t, hz[:m]),
                "placements": rows,
            }
        f = 0.5 * (hz[0] + hz[1]) if n > 1 else 1.3 * hz[0]
        x = tp.ods(system, n - 1, f)
        freqs = np.array([0.5 * hz[0], hz[0] * 1.001, f, 1.2 * hz[-1]])
        cases[name] = {
            "chain": {"masses": system.masses, "springs": system.stiffness, "dampers": system.damping},
            "hz": hz,
            "phi": phi,
            "targets": targets,
            "ods": {
                "force": n - 1,
                "hz": f,
                "x": _joint(x),
                "parts": _joint(tp.ods_parts(system, n - 1, f)),
                "parts_at_mode": _joint(tp.ods_parts(system, 0, hz[0] * 1.001)),
                "spectrum": {"freqs": freqs, "x": _joint(tp.ods_spectrum(system, 0, freqs))},
                "at_phase": tp.at_phase(x),
            },
            "grid": tp.spectrum_grid(hz, 50),
        }
    return plain({"cases": cases})


def live_planning() -> dict:
    """`view_models/live_planning.py` scripted: the graded chain driven on m3 between its first two modes, run until
    the ODS settles, a grip's change (m2 heavier, k2 stiffer), another frequency, another mass driven, other sensors and
    reference, a drive past every mode and a reset, the run's state after each, and the steady ODS it settles to."""
    from vib_tutorial.core import test_planning as tp
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import live_planning as lp

    system = ChainSystem(
        np.array([1.0, 2.0, 0.5, 1.2]), np.array([500.0, 300.0, 800.0, 400.0]), np.array([0.5, 8.0, 0.2, 1.0])
    )
    live = lp.LivePlanning(system, lp.Drive(mass=2, freq=3.0, force=1.5))
    steps = []

    def check(action: str) -> None:
        X = live.ods()
        T = live.measured()
        rows = live.record.size
        steps.append(
            {
                "action": action,
                "t": live.t,
                "h": live.h,
                "changed_at": live.changed_at,
                "edits": list(live.edits),
                "z": live.z,
                "force": live.force,
                "records": rows,
                "record_tail": live.record.y[max(0, rows - 3) : rows],
                "periods": live.drive_periods(),
                "ods": None if X is None else _joint(X),
                "measured": None if T is None else _joint(np.nan_to_num(T, nan=1e300)),
                "steady": _joint(tp.ods(live.system, live.drive.mass, live.drive.freq) * live.drive.force),
            }
        )

    live.advance(40.0)
    check("settled")
    live.set_system(ChainSystem(np.array([1.0, 2.6, 0.5, 1.2]), np.array([500.0, 420.0, 800.0, 400.0]), system.damping))
    live.advance(1.2)
    check("grip")
    live.set_drive(lp.Drive(mass=2, freq=4.5, force=1.5))
    live.advance(2.0)
    check("frequency")
    live.set_drive(lp.Drive(mass=0, freq=4.5, force=0.5))
    live.advance(3.0)
    check("mass driven")
    live.set_sensors(np.array([True, False, True, True]))
    live.set_reference(3)
    live.advance(0.5)
    check("sensors")
    live.set_drive(lp.Drive(mass=9, freq=60.0, force=1.0))
    live.advance(0.8)
    check("past every mode")
    live.reset()
    live.advance(0.6)
    check("reset")
    return plain({"steps": steps})


def variability() -> dict:
    """`core/variability.py`, its draws the app's generator's (`core/xoshiro.py`): the graded chain's scattered samples, its Monte Carlo
    (frequencies, receptances, the 5–95 % band) and first-order spreads, for two scatters; rings tuned and mistuned
    (twelve blades, seven, two, a weak coupling): the pattern, K, the modes (a tuned ring's pairs turned to cosine and
    sine waves), participation numbers, the band, the sweep's grid, the engine-order response for orders 3 and 0, the
    amplification and Whitehead's bound; and the amplification against mistuning over four patterns a level."""
    from vib_tutorial.core import variability as cv
    from vib_tutorial.core.model import ChainSystem

    system = ChainSystem(
        np.array([1.0, 2.0, 0.5, 1.2]), np.array([500.0, 300.0, 800.0, 400.0]), np.array([0.5, 8.0, 0.2, 1.0])
    )
    f = np.linspace(0.5, 8.0, 40)
    chains = {}
    for name, sc, seed in (
        ("springs", cv.Scatter(), 1),
        ("everything", cv.Scatter(mass=0.03, stiffness=0.08, damping=0.2), 7),
    ):
        draws = cv.samples(system, sc, 3, seed)
        mc = cv.monte_carlo(system, sc, 25, f, 3, 1, seed)
        low, high = mc.band()
        chains[name] = {
            "scatter": [sc.mass, sc.stiffness, sc.damping],
            "seed": seed,
            "samples": [[d.masses, d.stiffness, d.damping] for d in draws],
            "freqs": mc.freqs,
            "frf": mc.frf,
            "nominal_freqs": mc.nominal_freqs,
            "nominal_frf": mc.nominal_frf,
            "band": [low, high],
            "sigma": cv.sensitivity_sigma(system, sc),
        }
    rings = {}
    for name, ring in (
        ("tuned", cv.Ring()),
        ("mistuned", cv.Ring(mistuning=0.02, seed=3)),
        ("seven", cv.Ring(blades=7, coupling=0.1, mistuning=0.05, seed=2)),
        ("two", cv.Ring(blades=2, mistuning=0.01)),
        ("weak", cv.Ring(coupling=0.01, mistuning=0.03, seed=5)),
    ):
        d = ring.deltas()
        hz, phi = cv.ring_modes(ring)
        grid = cv.sweep_grid(ring, 30)
        rings[name] = {
            "ring": [ring.blades, ring.mass, ring.stiffness, ring.coupling, ring.zeta, ring.mistuning, ring.seed],
            "deltas": d,
            "K": ring.matrices(d)[2],
            "hz": hz,
            "phi": phi,
            "participation": cv.participation(phi),
            "band": list(cv.tuned_band(ring)),
            "grid": grid,
            "forced": {str(e): cv.forced(ring, e, grid) for e in (3, 0)},
            "amplification": cv.amplification(ring, 3),
            "whitehead": cv.whitehead(ring.blades),
        }
    levels = np.array([0.001, 0.01, 0.05])
    mean, top = cv.amplification_curve(cv.Ring(), 3, levels, 4)
    return plain(
        {
            "chain": {"masses": system.masses, "springs": system.stiffness, "dampers": system.damping},
            "f": f,
            "chains": chains,
            "rings": rings,
            "curve": {"levels": levels, "seeds": 4, "mean": mean, "top": top},
        }
    )


def live_ring() -> dict:
    """`view_models/live_ring.py` scripted, with the app's draws: six mistuned blades driven at engine order 2 in their
    band until the amplitudes settle, a blade gripped, the coupling changed, another frequency, a sweep through the band
    and on past its top, engine order 0, a reset; the run's state after each, and the steady response it settles to."""
    from dataclasses import replace

    from vib_tutorial.core import variability as cv
    from vib_tutorial.view_models import live_ring as lr

    ring = cv.Ring(blades=6, coupling=0.05, mistuning=0.02, seed=2)
    live = lr.LiveRing(ring, lr.Drive(engine_order=2, freq=16.4, force=1.5))
    steps = []

    def check(action: str) -> None:
        X = live.amplitudes()
        rows = live.record.size
        d = live.drive
        steps.append(
            {
                "action": action,
                "t": live.t,
                "h": live.h,
                "changed_at": live.changed_at,
                "edits": list(live.edits),
                "deltas": live.deltas,
                "freq": d.freq,
                "z": live.z,
                "peaks": live.peaks,
                "forces": live.forces(),
                "records": rows,
                "record_tail": live.record.y[max(0, rows - 3) : rows],
                "periods": live.drive_periods(),
                "amplitudes": None if X is None else _joint(X),
                "steady": d.force * cv.forced(live.ring, d.engine_order, np.array([d.freq]), live.deltas)[0],
            }
        )

    live.advance(30.0)
    check("settled")
    live.set_blade(1, 0.08)
    live.advance(1.2)
    check("grip")
    live.set_ring(replace(live.ring, coupling=0.1))
    live.advance(2.0)
    check("coupling")
    live.set_drive(lr.Drive(engine_order=2, freq=17.0, force=1.5))
    live.advance(2.0)
    check("frequency")
    live.set_drive(lr.Drive(engine_order=2, freq=15.5, force=1.5, sweep=0.5, to=17.5))
    live.advance(3.0)
    check("sweeping")
    live.advance(2.5)
    check("swept past the top")
    live.set_drive(lr.Drive(engine_order=0, freq=16.0, force=1.0))
    live.advance(1.0)
    check("engine order 0")
    live.reset()
    live.advance(0.6)
    check("reset")
    return plain({"steps": steps})


def _ring_panels(run, s, curves: dict) -> dict:
    """Every panel of Variability's ring as it runs, and its Ring modes and Forced tabs."""
    from vib_tutorial.view_models import variability as v

    n = run.n
    blades = v.blades_view(run)
    tr = v.trace(run, s.blade)
    key = (run.ring.blades, run.ring.coupling, run.drive.engine_order)
    forced = v.forced_view(run.ring, run.deltas, run.drive.engine_order)
    curves[key] = {"mean": forced.mean.y, "top": forced.top.y}
    return {
        "state": {"hz": s.hz, "blade": s.blade, "mode": s.mode, "pattern": list(s.pattern)},
        "t": run.t,
        "picture": v.ring_picture(run, 40.0, s.blade),
        "picture_at": v.ring_picture(run, 40.0, s.blade, at=1.0),
        "free_body": [v.free_body(run, j) for j in (s.blade, (s.blade + 1) % n)],
        "trace": {"picked": _every(tr.picked, 31), "tuned": tr.tuned, "span": list(tr.span), "top": tr.top},
        "blades": blades,
        "readout": v.readout(run, blades),
        "modes": [v.modes_view(run.ring, run.deltas, m) for m in sorted({s.mode, 2, n})],
        "forced": {
            "f": _every(forced.tuned, 23),
            "blades": [_every(c, 23) for c in forced.blades],
            "mean": forced.mean,
            "top": forced.top,
            "now": forced.now,
            "bound": forced.bound,
            "note": forced.note,
        },
    }


def variability_views() -> dict:
    """`view_models/variability.py`'s panels: the opening's ring and each ring trial
    resolved and run 6 s from rest, every panel (the ring drawn now and scrubbed back, two blades' free bodies, the
    trace, the blades over the tuned ring's and the readout, three of the Ring modes tab's modes, the Forced tab); a
    blade's spring set by hand, another pattern rolled and a sweep started, each `configure`d as the ring runs; the
    opening's chain and each scatter trial's Monte Carlo on the Scatter tab (the band, a few chains, the table, the
    histograms)."""
    import re
    from dataclasses import replace

    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.course.variability_trials import OPENING, TRIALS
    from vib_tutorial.view_models import variability as v

    rings, scatters, curves = {}, {}, {}
    for i, trial in enumerate((OPENING, *TRIALS)):
        name = trial.name or "opening"
        s = v.resolve(trial)
        if (trial.tab == v.TAB_SCATTER and trial.chain() is not None) or i == 0:
            system = trial.chain() or ChainSystem.uniform(4)
            sc = v.scatter(s)
            f, mc = v.chains(system, sc, s.count, v.frf_grid(system))
            view = v.chains_view(system, sc, f, mc)
            cells = re.findall(r"<t[dh][^>]*>(.*?)</t[dh]>", view.table)
            scatters[name] = {
                "chain": {"masses": system.masses, "springs": system.stiffness, "dampers": system.damping},
                "scatter": [s.mass, s.stiffness, s.damping],
                "count": s.count,
                "f": _every(view.nominal, 17),
                "low": _every(view.low, 17),
                "high": _every(view.high, 17),
                "samples": [_every(c, 17) for c in view.samples],
                "cells": cells,
                "peak": view.table.split("</table>")[1],
                "histograms": [
                    {"steps": h.steps, "normal": _every(h.normal, 13), "role": h.role, "name": h.name}
                    for h in view.histograms
                ],
                "span": view.span,
                "note": view.note,
            }
        if trial.tab == v.TAB_SCATTER and i > 0:
            continue
        run = v.live(s)
        run.advance(6.0)
        rings[name] = _ring_panels(run, s, curves)
        if name == "Mistune one blade":
            t = v.resolve(v.with_blade(s, 3, 4.0))
            v.configure(run, t)
            run.advance(2.0)
            rings["a blade set by hand"] = _ring_panels(run, t, curves)
            t = v.resolve(v.rolled(replace(t, mistuning=2.0)))
            v.configure(run, t)
            run.advance(1.5)
            rings["rolled"] = _ring_panels(run, t, curves)
        if i == 0:
            t = v.resolve(replace(s, sweep=True))
            v.configure(run, t)
            run.advance(2.0)
            rings["a sweep started"] = _ring_panels(run, t, curves)
    return plain(
        {
            "rings": rings,
            "scatters": scatters,
            "curves": [[*key, value] for key, value in curves.items()],
        }
    )


def _planning_panels(run, p) -> dict:
    """Every panel of Test planning's run and plan."""
    from vib_tutorial.view_models import planning as v

    tr = v.trace(run, 1)
    view = v.ods_view(run, p)
    pl = v.placement_view(p)
    parts = v.parts_view(run)
    return {
        "info": v.info(p),
        "chain": v.chain_picture(run),
        "chain_at": v.chain_picture(run, at=1.0),
        "free_body": [v.free_body(run, i) for i in range(run.n)],
        "trace": {
            "picked": _every(tr.picked, 41),
            "reference": _every(tr.reference, 41),
            "span": list(tr.span),
            "marks": list(tr.marks),
            "top": tr.top,
        },
        "ods": {
            "ods": view.ods,
            "quarter": view.quarter,
            "mode_shape": view.mode_shape,
            "measured": view.measured,
            "mode": view.mode,
            "macs": view.macs,
            "driven": view.driven,
            "reference": view.reference,
            "error": view.error,
            "periods": view.periods,
        },
        "readout": v.readout(run, view),
        "placement": {
            "modes": [{"name": m.name, "curve": m.curve, "role": m.role, "sensors": m.sensors} for m in pl.modes],
            "sensors": list(pl.sensors),
            "n": pl.n,
            "summary": pl.summary,
            "steps": {"head": list(pl.steps.head), "rows": pl.steps.rows},
            "steps_note": pl.steps_note,
            "compare": {"head": list(pl.compare.head), "rows": pl.compare.rows},
            "compare_note": pl.compare_note,
            "auto_mac": {"head": list(pl.auto_mac.head), "rows": pl.auto_mac.rows},
        },
        "spectrum": [[_every(c, 37), role] for c, role in v.spectrum_curves(run, p)],
        "dots": v.spectrum_dots(run),
        "parts": {"parts": parts.parts, "note": parts.note},
    }


def planning_views() -> dict:
    """Test planning's state, plan and panels (`view_models/planning.py`): the opening on the uniform chain and each
    trial on its own, resolved, planned and run from rest 6 s, every panel; the first trial's sensors toggled by hand
    (one taken off, one put on) and the run `configure`d to them, then to another force, frequency and reference, run
    on, every panel again."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.course.planning_trials import OPENING, TRIALS
    from vib_tutorial.view_models import planning as v

    chain = ChainSystem.uniform()
    cases = []
    for trial in (OPENING, *TRIALS):
        system = trial.chain() or chain
        s = v.resolve(trial, system)
        p = v.plan(s, system)
        run = v.live(s, system, p)
        run.advance(6.0)
        cases.append(
            {
                "trial": replace(trial, predict=None),
                "resolved": replace(s, predict=None),
                "plan": {"hz": p.hz, "sensors": list(p.sensors), "raised": p.raised, "keep": p.keep},
                "panels": _planning_panels(run, p),
            }
        )
    trial = TRIALS[0]
    system = trial.system()
    s = v.resolve(trial, system)
    p = v.plan(s, system)
    run = v.live(s, system, p)
    run.advance(3.0)
    s = v.toggled(s, p, p.sensors[0])
    p = v.plan(s, system)
    s = v.toggled(s, p, 0)
    p = v.plan(s, system)
    v.configure(run, s, p)
    run.advance(1.5)
    toggled = {"state": replace(s, predict=None), "panels": _planning_panels(run, p)}
    s = replace(s, force=3, hz=1.842, reference=0)
    v.configure(run, s, p)
    run.advance(2.5)
    configured = {"state": replace(s, predict=None), "panels": _planning_panels(run, p)}
    return plain({"cases": cases, "toggled": toggled, "configured": configured})


def planning_problems() -> dict:
    """Test planning's practice problems (`course/planning_trials.PROBLEMS`)."""
    from vib_tutorial.course.planning_trials import PROBLEMS
    from vib_tutorial.view_models.planning import PlanningState

    cases = _problems(PROBLEMS, lambda setup: PlanningState("", "", **setup))
    return {"about": "Test planning's practice problems (course/planning_trials.PROBLEMS)", "cases": cases}


def variability_problems() -> dict:
    """Variability's practice problems (`course/variability_trials.PROBLEMS`), a ring's pattern drawn by the app's own
    generator (`core/xoshiro.py`), as the port draws it."""
    from vib_tutorial.course.variability_trials import PROBLEMS
    from vib_tutorial.view_models.variability import VariabilityState

    cases = _problems(PROBLEMS, lambda setup: VariabilityState("", "", **setup))
    return {"about": "Variability's practice problems (course/variability_trials.PROBLEMS)", "cases": cases}


def _sparse(a, every: int) -> dict:
    """A long sequence kept small: its length, every `every`th value and its last."""
    a = np.asarray(a)
    return {"n": int(a.size), "every": a[::every], "last": a[-1] if a.size else None}


def _srs(sp, every: int = 7) -> dict:
    return {
        "f": _sparse(sp.f, every),
        "primary": [_sparse(sp.primary[0], every), _sparse(sp.primary[1], every)],
        "residual": [_sparse(sp.residual[0], every), _sparse(sp.residual[1], every)],
        "displacement": _sparse(sp.displacement, every),
    }


def shock() -> dict:
    """`core/shock.py`: every classical pulse sampled at its bank's rate (the record, its velocity change and end
    displacement, its Q = 10 spectrum over the bank); a half-sine's spectrum at ζ = 0 and one oscillator's response
    with its tail; the chain's absolute acceleration at a mass under a base half-sine (`chain_response`, the
    measured AT_A_MASS record) and a transient with noise and an offset, each with its spectrum; damped sines and
    wavelets synthesized to the target (the components, delays, amplitudes, the errors and rounds, the record); the
    bank widened round the chain's modes, the target, and the spectrum's log–log interpolation."""
    from vib_tutorial.core import shock as cs
    from vib_tutorial.core.modal import modal_analysis
    from vib_tutorial.core.model import ChainSystem

    chain = ChainSystem(np.array([1.0, 1.5, 0.8]), np.array([4000.0, 2500.0, 3000.0]), np.array([4.0, 2.0, 6.0]))
    out: dict = {"classical": {}, "measured": {}, "synthesized": {}}
    for shape in cs.CLASSICAL:
        pulse = cs.Pulse(shape, 12.0, 0.011)
        f = cs.bank(pulse)
        rec = cs.record(pulse, cs.sample_rate(pulse, f[-1]))
        sp = cs.srs(rec, f, 0.05)
        out["classical"][shape.value] = {
            "fs": rec.fs,
            "end": rec.end,
            "a": _sparse(rec.a, 23),
            "velocity_change": rec.velocity_change,
            "displacement_end": rec.displacement()[-1],
            "srs": _srs(sp),
            "maximax": _sparse(sp.maximax, 7),
            "at": sp.at(300.0),
        }
    half = cs.Pulse()
    f = cs.bank(half)
    rec = cs.record(half, cs.sample_rate(half, f[-1]))
    out["undamped"] = _srs(cs.srs(rec, f, 0.0))
    osc = cs.oscillator(rec, 7.5, 0.05, 0.3)
    out["oscillator"] = {
        "t": _sparse(osc.t, 41),
        "acceleration": _sparse(osc.acceleration, 41),
        "displacement": _sparse(osc.displacement, 41),
        "end": osc.end,
    }
    result = modal_analysis(chain)
    for name, pulse in (
        ("at a mass", cs.Pulse(cs.Shape.AT_A_MASS, 5.0, 0.02, mass=1)),
        ("transient", cs.Pulse(cs.Shape.TRANSIENT, 50.0, 0.01, noise=0.02, offset=0.01, seed=3)),
    ):
        f = cs.bank(pulse, result)
        rec = cs.record(pulse, cs.sample_rate(pulse, f[-1]), chain, result)
        sp = cs.srs(rec, f, 0.05)
        out["measured"][name] = {
            "fs": rec.fs,
            "a": _sparse(rec.a, 29),
            "velocity_change": rec.velocity_change,
            "bank": _sparse(f, 5),
            "srs": _srs(sp),
        }
    for shape in (cs.Shape.SINES, cs.Shape.WAVELETS):
        pulse = cs.Pulse(shape, 20.0, knee=8.0, seed=2)
        rec = cs.record(pulse, 1500.0)
        syn = rec.synthesis
        f = cs.bank(pulse)
        out["synthesized"][shape.value] = {
            "length": pulse.length,
            "band": list(pulse.band),
            "fs": rec.fs,
            "components": syn.f,
            "delay": syn.delay,
            "amplitude": syn.amplitude,
            "half_cycles": syn.half_cycles,
            "zeta": syn.zeta,
            "error": syn.error,
            "iterations": syn.iterations,
            "a": _sparse(rec.a, 31),
            "target": cs.target(pulse, f),
        }
    base = cs.record(cs.Pulse(cs.Shape.HAVERSINE, 3.0, 0.05), 2000.0)
    response = cs.chain_response(chain, np.r_[base.a, np.zeros(300)], base.fs)
    out["chain"] = {
        "fs": base.fs,
        "displacement": response.displacement[::13],
        "acceleration": response.acceleration[::13],
    }
    return plain(out)


def seismic() -> dict:
    """`core/seismic.py`: the uniform building, it with a tank and on bearings; the design spectrum on every ground
    at two dampings; the modes' frequencies, periods, Γ², effective masses, S_a and peaks (floors, drifts, shears;
    signs aren't compared: Γφ is) and their combinations by every rule (Der Kiureghian's ρ for CQC), for the
    building and it on bearings; a ground motion to the spectrum (the app's draws) and the first two records at
    0.25 g on ground D."""
    from vib_tutorial.core import seismic as se

    b = se.building()
    tank = se.with_tank(b, 0.02)
    bear = se.on_bearings(b)
    T = np.geomspace(0.02, 5.0, 60)
    spectra = {g: [se.design_sa(se.Design(0.3, g, z), T) for z in (0.05, 0.15)] for g in se.GROUNDS}
    modal = {}
    for name, system in (("building", b), ("tank", tank), ("bearings", bear)):
        m = se.modal(system, se.Design())
        rho = se.correlation(m.f, 0.05)
        modal[name] = {
            "f": m.f,
            "T": m.T,
            "gamma2": m.gamma**2,
            "gamma_phi": m.phi * m.gamma,
            "effective_mass": m.effective_mass,
            "sa": m.sa,
            "displacement": np.abs(m.displacement),
            "drift": np.abs(m.drift),
            "shear": np.abs(m.shear),
            "rho": rho,
            "combined": {r.value: se.combine(m.shear, r, rho) for r in se.Rule},
            "floors": {r.value: se.combine(m.displacement, r, rho) for r in se.Rule},
        }
    g = se.accelerogram(se.Design(), 1)
    recs = se.records(se.Design(0.25, se.GROUNDS[3]), 2)
    return plain(
        {
            "systems": {
                n: [s.masses, s.stiffness, s.damping] for n, s in (("building", b), ("tank", tank), ("bearings", bear))
            },
            "T": T,
            "spectra": spectra,
            "eta": [se.Design(zeta=z).eta for z in (0.02, 0.05, 0.3)],
            "modal": modal,
            "accelerogram": {"a": _sparse(g.a, 17), "f": g.f, "spectrum": g.spectrum},
            "records": [{"a": _sparse(r.a, 19), "spectrum": r.spectrum} for r in recs],
        }
    )


def live_shock() -> dict:
    """`view_models/live_shock.py`: the building with the row on the table, at rest, then a half-sine fired (its step
    and the record's samples a step); 0.3 s run in three calls of 0.1 s (the input, table, floors and row's
    accelerations every 9th sample, the peaks and which are reached), then the row's damping and an oscillator
    changed, the row moved onto floor 2, a heavier floor, a fourth floor; run 0.2 s after each, the state and the
    peaks; and a ground motion (record 2 at 0.2 g on ground B) fired on a fresh run, 1.5 s, the peaks."""
    from vib_tutorial.core import seismic as se
    from vib_tutorial.core import shock as cs
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import live_shock as ls

    b = se.building(3, 1e4, 2e6)

    def peaks(run) -> dict:  # plain now: a later change zeroes the arrays in place
        p = run.peaks
        return plain(
            {
                "primary": p.primary,
                "residual": p.residual,
                "when": p.when,
                "reached": [bool(r) for r in p.reached],
                "floor": p.floor,
                "drift": p.drift,
                "shear": p.shear,
                "base_shear": p.base_shear,
            }
        )

    def now(run) -> dict:
        return plain({"t": run.t, "h": run.h, "s": run.s, "edits": list(run.edits), "peaks": peaks(run)})

    run = ls.LiveShock(b)
    out: dict = {"rest": {"h": run.h, "freqs": run.freqs, "size": run.s.size}}
    run.fire(ls.Shot(cs.Pulse(cs.Shape.HALF_SINE, 30.0, 0.05)))
    out["fired"] = {"h": run.h, "end": run.end}
    for _ in range(3):
        run.advance(0.1)
    t, y = run.record.t[: run.record.size], run.record.y[: run.record.size]
    out["run"] = {"record_t": plain(t[::9]), "y": plain(y[::9]), **now(run)}
    steps = []
    for name, change in (
        ("zeta", lambda: run.set_row(run.freqs, 0.1)),
        ("one", lambda: run.set_row(np.r_[run.freqs[:-1], 40.0])),
        ("mount", lambda: run.set_mount(2)),
        ("heavier", lambda: run.set_building(ChainSystem(b.masses * [1, 2, 1], b.stiffness, b.damping))),
        ("floors", lambda: run.set_building(se.building(4, 1e4, 2e6))),
    ):
        change()
        run.advance(0.2)
        steps.append({"change": name, **now(run)})
    out["changes"] = steps
    quake = ls.LiveShock(b)
    quake.fire(ls.Shot(quake=True, design=se.Design(0.2, se.GROUNDS[1]), seed=2))
    for _ in range(15):
        quake.advance(0.1)
    out["quake"] = {"h": quake.h, "end": quake.end, **now(quake)}
    return plain(out)


def shock_views() -> dict:
    """`view_models/shock.py`'s panels: the state resolved (the duration from the building) and the row; for a
    half-sine on the page's chain, at rest, during the shot and after it, the table picture (now and scrubbed), the
    picked oscillator's free body and trace, the dots, the readout, and the Spectrum and Building tabs by every rule;
    then the row on floor 2 and the building on bearings, after a terminal-peak sawtooth; an earthquake on the
    five-story building (the Building tab and the dots); and the Design tab on three grounds."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.core.seismic import Rule, building
    from vib_tutorial.core.shock import Shape
    from vib_tutorial.view_models import shock as vs
    from vib_tutorial.view_models.chain_state import elements

    chain = ChainSystem(np.array([1.0, 1.0, 1.0, 1.0]), np.array([400.0] * 4), np.array([2.0] * 4))

    def picture(p) -> dict:
        return plain(
            {
                "table": list(p.table),
                "floors": p.floors,
                "columns": p.columns,
                "reeds": p.reeds,
                "tips": p.tips,
                "reached": list(p.reached),
                "picked": p.picked,
                "shelf": p.shelf,
                "spots": [[w, i, x, y] for w, i, x, y in p.spots],
            }
        )

    def panels(run, s) -> dict:
        fb = vs.free_body(run, s.picked)
        tr = vs.trace(run, s.picked)
        d = vs.dots(run, s.picked)
        sp = vs.spectrum_view(run)
        out = {
            "t": run.t,
            "picture": picture(vs.table_picture(run, s.picked)),
            "free_body": {
                "arrows": [[a.name, a.value, a.label] for a in fb.arrows],
                "net": fb.net.value,
                "scale": fb.scale,
            },
            "trace": {
                "picked": _sparse(tr.picked.y, 11),
                "table": _sparse(tr.table.y, 11),
                "t": _sparse(tr.picked.x, 11),
                "span": list(tr.span),
                "top": tr.top,
                "end": tr.end,
            },
            "dots": {"reached": d.reached, "rising": d.rising, "modes": list(d.modes), "picked": d.picked},
            "readout": vs.readout(run, s.picked),
            "spectrum": None
            if sp is None
            else {
                "maximax": _sparse(sp.maximax.y, 7),
                "primary": _sparse(sp.primary.y, 7),
                "residual": _sparse(sp.residual.y, 7),
                "pseudo_velocity": _sparse(sp.pseudo_velocity.y, 7),
                "f": _sparse(sp.maximax.x, 7),
                "peak": sp.peak,
                "impulse": _sparse(sp.impulse.y, 7),
                "note": sp.note,
            },
            "building": {},
        }
        for rule in Rule:
            b = vs.building_view(run, rule)
            out["building"][rule.value] = (
                None
                if b is None
                else {
                    "f": b.f,
                    "share": b.share,
                    "run": b.run,
                    "rule": b.rule,
                    "rules": b.rules,
                    "table": b.table,
                    "note": b.note,
                }
            )
        return plain(out)

    s = vs.resolve(vs.ShockState("", ""), chain)
    run = vs.live(s, chain)
    out: dict = {"resolved": {"duration": s.duration, "mount": s.mount, "picked": s.picked}, "freqs": run.freqs}
    out["rest"] = panels(run, s)
    vs.fire(run, s)
    for name, seconds in (("during", 0.05), ("after", 1.5), ("long", 6.0)):
        while run.t - run.changed_at < seconds - 1e-9:
            run.advance(min(0.1, seconds - (run.t - run.changed_at)))
        out[name] = panels(run, s)
    out["scrubbed"] = picture(vs.table_picture(run, 7, at=run.changed_at + 0.08))
    s2 = vs.resolve(replace(s, shape=Shape.TERMINAL_PEAK, mount=2, bearings=True, picked=9, q=25.0), chain)
    vs.configure(run, s2, chain)
    vs.fire(run, s2)
    while run.t - run.changed_at < 2.0 - 1e-9:
        run.advance(0.1)
    out["floor"] = {
        "freqs": run.freqs,
        "system": [run.building.masses, run.building.stiffness, run.building.damping],
        **panels(run, s2),
    }
    quake = vs.ShockState("", "", quake=True, pga=0.25, ground=3, record=2, **elements(building(5)))
    q = vs.resolve(quake, chain)
    qrun = vs.live(q, chain)
    vs.fire(qrun, q)
    while qrun.t - qrun.changed_at < 4.0 - 1e-9:
        qrun.advance(0.1)
    qp = panels(qrun, q)
    out["quake"] = {
        "freqs": qrun.freqs,
        "dots": qp["dots"],
        "building": qp["building"],
        "readout": qp["readout"],
        "picture": qp["picture"],
    }
    designs = {}
    for name, state in (
        ("C", quake),
        ("A at 15 %", replace(quake, ground=0, zeta_design=15.0)),
        ("bearings", replace(quake, bearings=True)),
    ):
        d = vs.design_view(state, chain)
        designs[name] = plain(
            {
                "target": _sparse(d.target.y, 9),
                "T": _sparse(d.target.x, 9),
                "mean": _sparse(d.mean.y, 5),
                "mean_T": _sparse(d.mean.x, 5),
                "modes": d.modes,
                "shear": d.shear,
                "drift": d.drift,
                "note": d.note,
            }
        )
    out["design"] = designs
    return plain(out)


def shock_problems() -> dict:
    """Shock and earthquakes' practice problems (`course/shock_trials.PROBLEMS`, the earthquakes' with them)."""
    from vib_tutorial.course.shock_trials import PROBLEMS
    from vib_tutorial.view_models.shock import ShockState

    cases = _problems(PROBLEMS, lambda setup: ShockState("", "", **setup), digits=9)
    return {"about": "Shock and earthquakes' practice problems (course/shock_trials.PROBLEMS)", "cases": cases}


def quarter_car() -> dict:
    """`core/quarter_car.py`: the quarter car's matrices, modes and ζ; |H|² of each output at a few frequencies; the
    grid and the response on a class C road at 20 m/s (every 97th line); a tradeoff over three springs and four
    dampers and the best damper for each output; the half car's matrices, modes and ends, at two dynamic indices; a
    road's σ, its laid PSD; a laid road (seed 3, class D) 300 knots with a bump laid after the first 100."""
    from vib_tutorial.core import quarter_car as qc

    car = qc.Car()
    M, C, K = car.matrices()
    f = np.array([0.3, 1.24, 3.0, 11.8, 40.0])
    H = qc.transfer(car, f)
    road = qc.Road("C", 20.0)
    r = qc.response(car, road)
    springs, dampers = np.array([15e3, 20e3, 30e3]), np.array([500.0, 1000.0, 2000.0, 4000.0])
    t = qc.tradeoff(car, road, springs, dampers)
    halves = []
    for index in (1.0, 0.8):
        h = qc.HalfCar(index=index)
        Mh, Ch, Kh, E = h.matrices()
        halves.append(
            {
                "index": index,
                "M": Mh,
                "C": Ch,
                "K": Kh,
                "inputs": E,
                "modes": h.modes(),
                "ends": h.ends(),
                "weights": h.weights,
                "inertia": h.inertia,
            }
        )
    laid = qc.LaidRoad("D", 3)
    first = laid.take(100)
    laid.lay_bump(0.05, 0.5, 10)
    rest = laid.take(200)
    return plain(
        {
            "car": {"M": M, "C": C, "K": K, "modes": car.modes(), "zeta": car.body_zeta(), "weight": car.weight},
            "transfer": {"f": f, **{o.value: np.abs(H[o]) ** 2 for o in qc.OUTPUTS}},
            "grid": _sparse(qc.grid(car), 97),
            "response": {
                **{o.value: _sparse(r.psd[o], 97) for o in qc.OUTPUTS},
                "rms": [r.rms[o] for o in qc.OUTPUTS],
                "load_ratio": r.load_ratio,
                "lift": r.lift_probability,
            },
            "tradeoff": {"springs": springs, "dampers": dampers, "body": t.body, "tyre": t.tyre, "travel": t.travel},
            "best": {o.value: qc.best_damper(car, road, o, dampers) for o in qc.OUTPUTS},
            "half": halves,
            "sigma": {g: qc.road_sigma(g) for g in "ACE"},
            "road_psd": qc.road_psd("C", 20.0, f),
            "laid": {"first": first, "rest": rest},
        }
    )


def live_car() -> dict:
    """`view_models/live_car.py`: the quarter car at rest, then 3 s at 20 m/s on class C (seed 1) in three calls (the
    record every 41st row, the RMS, the lift, the blocks); the car softened and made heavier as it drives, a bump, a
    new speed and class, each run on 1 s; the half car set down, 2 s, a new wheelbase, 1 s; and a minute's drive on a
    fresh run: the RMS, the Welch spectra (every 9th line) and the prediction at their lines."""
    from dataclasses import replace

    from vib_tutorial.core import quarter_car as qc
    from vib_tutorial.view_models import live_car as lc

    def now(run) -> dict:
        size = run.record.size
        return plain(
            {
                "t": run.t,
                "h": run.h,
                "z": run.z,
                "under": run.under(),
                "rms": run.rms(),
                "lift": run.lift(),
                "blocks": run.blocks(),
                "counted": run.counted(),
                "edits": list(run.edits),
                "jumps": [[j.t, j.energy, j.cause] for j in run.jumps],
                "ahead": run.ahead()[::7],
                "last": run.record.y[size - 1] if size else None,
            }
        )

    run = lc.LiveCar()
    out: dict = {"rest": now(run)}
    for _ in range(3):
        run.advance(1.0)
    size = run.record.size
    out["drive"] = {"record_t": plain(run.record.t[:size:41]), "y": plain(run.record.y[:size:41]), **now(run)}
    steps = []
    for name, change in (
        ("softer", lambda: run.set_car(replace(run.car, spring=15e3, damper=800.0))),
        ("heavier", lambda: run.set_car(replace(run.car, sprung=400.0, unsprung=30.0))),
        ("bump", lambda: run.bump(0.05, 0.5)),
        ("speed", lambda: run.set_speed(30.0)),
        ("grade", lambda: run.set_grade("D")),
        ("half", lambda: run.set_body(qc.HalfCar())),
        ("half heavier", lambda: run.set_half(replace(run.half, mass=700.0, spring_r=26e3))),
        ("wheelbase", lambda: run.set_half(replace(run.half, rear=1.6))),
        ("quarter", lambda: run.set_body(None)),
    ):
        change()
        run.advance(2.0 if name == "half" else 1.0)
        steps.append({"change": name, **now(run)})
    out["changes"] = steps
    minute = lc.LiveCar()
    for _ in range(60):
        minute.advance(1.0)
    s = minute.spectra()
    lines = s.f[1::9]
    out["minute"] = {
        **now(minute),
        "block_seconds": minute.block_seconds(),
        "f": plain(lines),
        "psd": plain(s.psd[1::9]),
        "prediction": plain(minute.prediction(lines)),
    }
    half = lc.LiveCar(half=qc.HalfCar(), speed=15.0)
    half.advance(1.0)
    out["half"] = {**now(half), "prediction": plain(half.prediction(np.array([0.5, 1.2, 3.0, 11.0])))}
    return plain(out)


def quarter_car_views() -> dict:
    """`view_models/quarter_car.py`'s panels: the opening state's run at rest (the car drawn, the free body, the
    trace, the readout, the PSD tab with its theory); 12 s of driving (the car drawn now and 0.5 s back, the free
    body, the trace, the readout, each channel's PSD tab, the Trade-off tab); the damper softened as it drives, 1 s
    on; the half car switched on (the state configured), 3 s on: its panels and the Half car tab; and the Half car tab
    at a dynamic index of 0.8, at rest."""
    from dataclasses import replace

    from vib_tutorial.view_models import quarter_car as vq

    def picture(p) -> dict:
        return {
            "road": [p.road.x, p.road.y],
            "tyres": [p.tyres.x, p.tyres.y],
            "springs": [p.springs.x, p.springs.y],
            "dampers": [p.dampers.x, p.dampers.y],
            "wheels": [list(w) for w in p.wheels],
            "body": [p.body.x, p.body.y],
            "rest": [p.rest.x, p.rest.y],
            "spots": [[n, x, y] for n, x, y in p.spots],
            "values": [list(v) for v in p.values],
            "x_range": list(p.x_range),
        }

    def fb(run) -> dict:
        f = vq.free_body(run)
        return {
            "arrows": [[a.name, a.value, a.label, a.at, a.direction] for a in f.arrows],
            "net": [f.net.name, f.net.value, f.net.label, f.net.at, f.net.direction],
            "scale": f.scale,
            "outline": None if f.outline is None else {"boxes": f.outline.boxes, "pins": f.outline.pins},
        }

    def tr(run) -> dict:
        t = vq.trace(run)
        return {
            "n": int(t.road.x.size),
            "road": t.road.y[::23],
            "wheel": t.wheel.y[::23],
            "body": t.body.y[::23],
            "rear": t.rear.y[::23],
            "span": list(t.span),
            "top": t.top,
            "marks": list(t.marks),
        }

    def psd(run, channel, theory) -> dict:
        v = vq.psd_view(run, channel, theory)
        return {
            "built": [v.built.x[::5], v.built.y[::5]],
            "theory": [v.theory.x[::29], v.theory.y[::29]],
            "modes": list(v.modes),
            "title": v.title,
            "unit": v.unit,
            "note": v.note,
        }

    def trade(s, run) -> dict:
        v = vq.trade_view(s, run)
        return {
            "curves": [[c.x[::5], c.y[::5]] for c in v.curves],
            "labels": list(v.labels),
            "now": [v.now.x, v.now.y],
            "drive": [v.drive.x, v.drive.y],
            "note": v.note,
        }

    def half(s, run) -> dict:
        v = vq.half_view(s, run)
        return {
            "bounce": v.bounce.y[::37],
            "pitch": v.pitch.y[::37],
            "modes": list(v.modes),
            "ends": list(v.ends),
            "note": v.note,
        }

    s = vq.CarState("", "")
    run = vq.live(s)
    out: dict = {
        "rest": plain(
            {
                "picture": picture(vq.car_picture(run, 1.0)),
                "peak": vq.peak(run),
                "free_body": fb(run),
                "trace": tr(run),
                "readout": vq.readout(run),
                "psd": psd(run, vq.BODY, True),
            }
        )
    }
    for _ in range(12):
        run.advance(1.0)
    out["drive"] = plain(
        {
            "peak": vq.peak(run),
            "picture": picture(vq.car_picture(run, 2.0)),
            "back": picture(vq.car_picture(run, 2.0, run.t - 0.5)),
            "peak_back": vq.peak(run, run.t - 0.5),
            "free_body": fb(run),
            "trace": tr(run),
            "readout": vq.readout(run),
            "psd": [psd(run, c, c != vq.TRAVEL) for c in range(3)],
            "trade": trade(s, run),
        }
    )
    softer = replace(s, damper=830.0)
    vq.configure(run, softer)
    run.advance(1.0)
    out["softer"] = plain({"readout": vq.readout(run), "free_body": fb(run), "trace": tr(run)})
    halved = replace(softer, half=True)
    vq.configure(run, halved)
    for _ in range(3):
        run.advance(1.0)
    out["half"] = plain(
        {
            "picture": picture(vq.car_picture(run, 2.0)),
            "free_body": fb(run),
            "trace": tr(run),
            "readout": vq.readout(run),
            "half": half(halved, run),
            "psd": psd(run, vq.TYRE, True),
            "trade": trade(halved, run),
        }
    )
    pitched = vq.CarState("", "", index=0.8)
    out["index"] = plain(half(pitched, vq.live(pitched)))
    return out


def quarter_car_problems() -> dict:
    """The Quarter-car's practice problems (`course/quarter_car_trials.PROBLEMS`)."""
    from vib_tutorial.course.quarter_car_trials import PROBLEMS
    from vib_tutorial.view_models.quarter_car import CarState

    cases = _problems(PROBLEMS, lambda setup: CarState("", "", **setup), digits=9)
    return {"about": "The Quarter-car's practice problems (course/quarter_car_trials.PROBLEMS)", "cases": cases}


def fatigue() -> dict:
    """`core/fatigue.py`: the rates of three moment sets; two S–N curves' cycles, the narrow-band and Dirlik damage
    rates, Dirlik's parameters and both range densities; a fixed record's reversals and rainflow count, and the
    live counter fed it in uneven pieces (its counts, stack, numbers, recent reversals, closed cycles, residue);
    Miner's sum and a histogram of the count."""
    from vib_tutorial.core import fatigue as fa

    moments = [[400.0, 1200.0, 4000.0, 2e5], [900.0, 9e3, 1.2e5, 4e7], [100.0, 150.0, 300.0, 1500.0]]
    curves = [fa.Curve(), fa.Curve(5.0, 100.0, 1e6)]
    S = np.linspace(0.0, 200.0, 9)
    rates = []
    for m in moments:
        r = fa.rates_of(np.array(m))
        rates.append(
            {
                "moments": m,
                "rates": [r.sigma, r.nu0, r.nup, r.alpha2, r.xm],
                "dirlik_parameters": fa.dirlik_parameters_of(r),
                "dirlik_pdf": fa.dirlik_pdf_of(r, S),
                "rayleigh_pdf": fa.rayleigh_pdf_of(r.sigma, S),
                "narrow_band": [fa.narrow_band_rate(r, c) for c in curves],
                "dirlik": [fa.dirlik_rate(r, c) for c in curves],
            }
        )
    t = np.arange(400) * 0.013
    x = 30.0 * np.sin(2.1 * t) + 12.0 * np.sin(17.3 * t + 0.4) + 5.0 * np.sin(41.0 * t + 1.1)
    x[50:53] = x[50]  # a flat run: no reversal in it
    ranges, counts = fa.rainflow(x)
    live = fa.Rainflow()
    for a, b in ((0, 1), (1, 7), (7, 120), (120, 121), (121, 333), (333, 400)):
        live.add(x[a:b])
    edges = np.linspace(0.0, 100.0, 11)
    hist, _ = np.histogram(ranges, bins=edges, weights=counts)
    residue = live.residue()
    return plain(
        {
            "S": S,
            "curves": [[c.b, c.s_ref, c.n_ref, c.K, c.cycles(50.0)] for c in curves],
            "rates": rates,
            "record": x,
            "reversals": fa.reversals(x),
            "rainflow": {"ranges": ranges, "counts": counts},
            "live": {
                "ranges": live.ranges,
                "counts": live.counts,
                "stack": live.stack,
                "ids": live.ids,
                "read": live.read,
                "recent": [list(r) for r in live.recent],
                "closed": [list(c) for c in live.closed],
                "residue": {"ranges": residue[0], "counts": residue[1]},
            },
            "miner": [fa.miner(ranges, counts, c) for c in curves],
            "edges": edges,
            "histogram": hist,
        }
    )


def live_fatigue() -> dict:
    """`view_models/live_fatigue.py`: the opening bracket's spectral estimate (every 37th line); its run (seed 1) at
    rest, 3 s in three calls; a heavier payload as it runs, 1 s; a higher level, 1 s; a steeper curve; settled, 1 s;
    reset; and the notes' minute on a fresh run (its count, damage and rate)."""
    from dataclasses import replace

    from vib_tutorial.core import fatigue as fa
    from vib_tutorial.view_models import live_fatigue as lf

    def now(run) -> dict:
        ranges, counts = run.counted()
        t, d = run.damage_history()
        st, sy = run.stress_trace(0.02)
        return plain(
            {
                "t": run.t,
                "h": run.step_size(),
                "cycles": run.cycles(),
                "damage": run.damage(),
                "rate": run.damage_rate(),
                "counted_for": run.counted_for(),
                "ranges": ranges[-12:],
                "counts": counts[-12:],
                "read": run.rainflow.read,
                "stack": run.rainflow.stack[-8:],
                "histogram": run.histogram(np.linspace(0.0, 120.0, 13)),
                "history": {"t": t[::5], "d": d[::5], "last": [t[-1], d[-1]]},
                "trace": {"t": st[::9], "stress": sy[::9]},
                "state": run.state,
                "acceleration": run.acceleration(),
                "edits": list(run.edits),
                "jumps": [[j.t, j.energy, j.cause] for j in run.jumps],
            }
        )

    def spectral(sp) -> dict:
        r = sp.rates
        return plain(
            {
                "f": sp.f[::37],
                "psd": sp.psd[::37],
                "lines": sp.f.size,
                "rates": [r.sigma, r.nu0, r.nup, r.alpha2, r.xm],
                "narrow_band": sp.narrow_band,
                "dirlik": sp.dirlik,
            }
        )

    run = lf.LiveFatigue()
    out: dict = {"spectral": spectral(lf.spectral(lf.Bracket(), lf.OPENING, fa.Curve())), "rest": now(run)}
    for _ in range(3):
        run.advance(1.0)
    out["run"] = now(run)
    out["prediction"] = spectral(run.prediction())
    run.set_bracket(replace(run.bracket, payload=1.5))
    run.advance(1.0)
    out["payload"] = now(run)
    run.set_input(replace(lf.OPENING, level=0.04))
    run.advance(1.0)
    out["level"] = now(run)
    run.set_curve(fa.Curve(5.0, 100.0, 1e6))
    out["curve"] = now(run)
    run.settle()
    run.advance(1.0)
    out["settled"] = now(run)
    run.reset()
    out["reset"] = now(run)
    minute = lf.LiveFatigue()
    for _ in range(60):
        minute.advance(1.0)
    out["minute"] = plain({"cycles": minute.cycles(), "damage": minute.damage(), "rate": minute.damage_rate()})
    return out


def fatigue_views() -> dict:
    """`view_models/fatigue.py`'s panels: the opening state's run at rest (the bracket drawn, the free body, the
    trace, the readout, each tab); 4 s of running (each panel, the bracket 0.3 s back); a heavier payload and a
    steeper curve as it runs (the state configured), 1 s on; and Dirlik's life of three setups."""
    from dataclasses import replace

    from vib_tutorial.course.fatigue_trials import dirlik_hours
    from vib_tutorial.view_models import fatigue as vf

    def drawing(d) -> dict:
        return {
            "x": d.x,
            "ground": d.ground,
            "peak": d.peak,
            "force": d.force,
            "target": d.target,
            "scale": d.force_scale,
        }

    def fb(run) -> dict:
        f = vf.free_body(run)
        return {"arrows": [[a.name, a.symbol, a.value, a.role] for a in f.arrows], "net": f.net.value, "scale": f.scale}

    def line(c) -> list:
        return [c.x, c.y]

    def panels(run) -> dict:
        tv = vf.trace(run)
        rv = vf.rainflow_view(run)
        gv = vf.ranges_view(run)
        dv = vf.damage_view(run)
        return {
            "t": run.t,
            "modes": vf.modes(run),
            "drawing": drawing(vf.chain_drawing(run)),
            "free_body": fb(run),
            "trace": {
                "stress": [tv.stress.x[::11], tv.stress.y[::11]],
                "size": tv.stress.x.size,
                "sigma": tv.sigma,
                "span": list(tv.span),
                "marks": list(tv.marks),
            },
            "readout": vf.readout(run),
            "rainflow": {
                "reversals": line(rv.reversals),
                "open": line(rv.open),
                "full": [list(c) for c in rv.full],
                "half": [list(c) for c in rv.half],
                "span": list(rv.span),
                "note": rv.note,
            },
            "ranges": {
                name: line(getattr(gv, name))
                for name in ("counted", "rayleigh", "dirlik", "counted_damage", "rayleigh_damage", "dirlik_damage")
            }
            | {"note": gv.note},
            "damage": {name: line(getattr(dv, name)) for name in ("sn", "reference", "dirlik", "narrow")}
            | {
                "spectrum": [dv.spectrum.x[::7], dv.spectrum.y[::7]],
                "spectrum_size": dv.spectrum.x.size,
                "counted": [dv.counted.x[::3], dv.counted.y[::3]],
                "note": dv.note,
            },
        }

    s = vf.FatigueState("", "")
    run = vf.live(s)
    out: dict = {"rest": panels(run)}
    for _ in range(4):
        run.advance(1.0)
    out["run"] = panels(run)
    out["back"] = drawing(vf.picture_at(run, run.t - 0.3))
    s2 = replace(s, payload=2.0, b=5.0)
    vf.configure(run, s2)
    run.advance(1.0)
    out["changed"] = panels(run)
    out["lives"] = [vf.life(r) for r in (0.0, 1e-9, 1e-6, 1e-4, 1e-2, 1.0)]
    out["dirlik_hours"] = [dirlik_hours(x) for x in (s, s2, replace(s, zeta=5.0))]
    return plain(out)


def fatigue_problems() -> dict:
    """Fatigue's practice problems (`course/fatigue_trials.PROBLEMS`)."""
    from vib_tutorial.course.fatigue_trials import PROBLEMS
    from vib_tutorial.view_models.fatigue import FatigueState

    cases = _problems(PROBLEMS, lambda setup: FatigueState("", "", **setup), digits=9)
    return {"about": "Fatigue's practice problems (course/fatigue_trials.PROBLEMS)", "cases": cases}


def radiation() -> dict:
    """`core/radiation.py` on two plates (steel 3 mm, aluminium 6 mm): the critical frequency, wavenumbers, the
    infinite plate's efficiency, Wallace's σ_mn for orders 1–4 by 1–3 at four frequencies, the low-frequency limit,
    third octaves and their edges, Maidanik's σ and the radiation loss factor across f_c, the oblique and field
    transmission (η 0.01 and 0.1) and the mass law; the half-wave transforms (their limits included), the plane wave's
    modal forces at two angles, the incident power, a panel's radiated power for three velocity patterns at four
    frequencies, and a pressure slice."""
    import math

    import numpy as np

    from vib_tutorial.core import beams_plates as bp
    from vib_tutorial.core import radiation as rad

    plates = {
        "steel": bp.Plate(0.6, 0.4, 0.003, bp.Material()),
        "aluminium": bp.Plate(0.9, 0.7, 0.006, bp.Material(70e9, 0.33, 2700.0)),
    }
    freqs = [50.0, 400.0, 2000.0, 6000.0]
    out: dict = {}
    for name, plate in plates.items():
        fc = rad.critical_frequency(plate)
        sweep = [0.2 * fc, 0.45 * fc, 0.8 * fc, fc, 1.3 * fc, 4.0 * fc]
        ms, ns = np.array([1, 2, 3, 4]), np.array([1, 2, 3])
        mm, nn = np.meshgrid(np.arange(1, 6), np.arange(1, 5), indexing="ij")
        mm, nn = mm.ravel(), nn.ravel()
        patterns = {
            "one": np.where((mm == 1) & (nn == 1), 1.0 + 0j, 0.0),
            "two": np.where((mm == 2) & (nn == 1), 1.0 + 0j, 0.0) + np.where((mm == 3) & (nn == 2), 0.4j, 0.0),
            "many": np.exp(1j * (0.7 * mm - 0.3 * nn)) / (mm * nn) ** 1.2,
        }
        out[name] = {
            "fc": fc,
            "kb": [float(rad.bending_wavenumber(plate, f)) for f in freqs],
            "wave": [float(rad.wave_efficiency(f, fc)) for f in sweep],
            "modal": {str(f): rad.modal_efficiency(plate, ms, ns, f) for f in freqs},
            "low": [float(rad.low_frequency_efficiency(plate, 3, 1, f)) for f in freqs],
            "sweep": sweep,
            "maidanik": [float(rad.maidanik(plate, f)) for f in sweep],
            "loss": [rad.radiation_loss_factor(plate, f) for f in sweep],
            "oblique": [float(rad.oblique_transmission(plate, 0.01, f, np.array([0.4]))[0]) for f in sweep],
            "tl": {str(eta): list(rad.transmission_loss(plate, eta, np.array(sweep))) for eta in (0.01, 0.1)},
            "tl_normal": list(rad.transmission_loss(plate, 0.01, np.array(sweep), limit=math.radians(60))),
            "mass_law": [float(rad.mass_law(plate, f)) for f in sweep],
            "forces": {str(ang): rad.plane_wave_forces(plate, mm, nn, ang, 700.0) for ang in (0.0, 0.6)},
            "incident": rad.incident_power(plate, 0.6),
            "power": {k: [rad.radiated_power(plate, mm, nn, u, f) for f in freqs] for k, u in patterns.items()},
            "slice": rad.pressure_slice(
                plate,
                mm,
                nn,
                patterns["many"],
                900.0,
                np.linspace(-0.1, plate.a + 0.1, 7),
                np.array([0.02, 0.3]),
                0.5 * plate.b,
            ),
        }
    kap = np.array([-30.0, -2 * math.pi / 0.6, 0.0, 5.0, 3 * math.pi / 0.6, 40.0])
    out["transform"] = {"kappa": kap, "x": rad.half_wave_transform(np.array([1, 2, 3]), 0.6, kap)}
    out["octaves"] = list(rad.third_octaves(45.0, 5100.0))
    lo, hi = rad.band_edges(np.array(out["octaves"]))
    out["edges"] = [list(lo), list(hi)]
    return plain(out)


def live_acoustics() -> dict:
    """`view_models/live_acoustics.py`: the mode counts, first modes and paces of four panels; the opening panel
    shaken at 300 Hz in 2 ms frames until a point lands (when, the point, the probe's weights, the slice's axes and
    every fourth value of it, the exact steady phasors); the loss factor changed as it runs (the same modes), then the
    thickness (rebuilt, its momentum kept), the shape after each (every 37th value); then sound at 30° and 800 Hz on
    the thicker panel until a point lands (its transmission loss), the recorder's points and keys at the end."""
    import math
    from dataclasses import replace

    from vib_tutorial.view_models import live_acoustics as la

    panels = [
        la.Panel(),
        la.Panel(0.9, 0.7, 0.006, "Aluminum", 0.02),
        la.Panel(0.5, 0.5, 0.004, "Glass", 0.005),
        la.Panel(1.2, 0.3, 0.001, "Steel", 0.01),
    ]
    out: dict = {
        "panels": [
            {"count": la.mode_count(p.plate), "first": la.first_mode(p), "pace": la.pace(p, la.Drive())} for p in panels
        ]
    }

    def point(p) -> dict:
        return {
            "freq_hz": p.freq_hz,
            "v2": p.v2,
            "radiated": p.radiated,
            "sigma": p.sigma,
            "eta_rad": p.eta_rad,
            "power_in": p.power_in,
            "dissipated": p.dissipated,
            "tl": None if math.isnan(p.tl) else p.tl,
            "level": p.level,
        }

    def until_landed(run, most: float) -> float:
        while not run.landed and run.t < most:
            run.advance(0.002)
        return run.t

    run = la.LiveAcoustics()
    out["opening"] = {"count": run.m.size, "m": run.m[:30], "n": run.n[:30], "norm": run.norm}
    run.set_drive(replace(run.drive, freq_hz=300.0))
    out["settle"] = run.settle_time()
    out["shaker"] = {
        "landed_at": until_landed(run, 3.0),
        "point": point(run.recorder.points[-1]),
        "weights": run.probe_weights()[::17],
        "axes": [list(a) for a in run.slice_axes()],
        "slice": run.slice(run.landed_phasors).ravel()[::4],
        "steady": run.steady_phasors()[::13],
        "phasors": run.landed_phasors[::13],
    }
    for _ in range(20):
        run.advance(0.002)
    run.set_panel(replace(run.panel, loss=0.03))
    out["loss"] = {"t": run.t, "shape": run.shape().ravel()[::37], "landed": run.landed, "edits": list(run.edits)}
    for _ in range(10):
        run.advance(0.002)
    run.set_panel(replace(run.panel, thickness=0.004))
    out["thicker"] = {
        "count": run.m.size,
        "shape": run.shape().ravel()[::37],
        "theta": run.theta(),
        "edits": list(run.edits),
    }
    for _ in range(10):
        run.advance(0.002)
    out["thicker"]["later"] = run.shape().ravel()[::37]
    run.set_drive(replace(run.drive, kind=la.Kind.SOUND, freq_hz=800.0, angle=30.0))
    out["sound"] = {
        "landed_at": until_landed(run, 3.0),
        "point": point(run.recorder.points[-1]),
        "mean": run.mean_shapes()[::17],
        "points": len(run.recorder.points),
        "current": len(run.recorder.current(run.key)),
    }
    run.reset()
    out["reset"] = {"t": run.t, "points": len(run.recorder.points), "landed": run.landed}
    return plain(out)


def acoustics_views() -> dict:
    """`view_models/acoustics.py`'s panels: the opening state's run at rest (the panel and the slice drawn, the free
    body, the readout, the three tabs); driven at 500 Hz in 2 ms frames with the envelope sampled each frame until a
    point lands (each panel, the slice with the landed field and the caption once the drive moves on); then the state
    changed to sound at 45° on 6 mm aluminum (configured) until a point lands (each panel); and the three tabs' curves
    for a glass panel at 30°."""
    from dataclasses import replace

    from vib_tutorial.view_models import acoustics as va
    from vib_tutorial.view_models.live_acoustics import Kind

    def line(c) -> list:
        return [c.x, c.y]

    def panels(run, env, field=None, field_hz=0.0) -> dict:
        pd = va.panel_drawing(run)
        sd = va.slice_drawing(run, field, field_hz)
        fb = va.free_body(run)
        tv = va.trace(run, env)
        rv, tr, sv = va.radiation_view(run), va.transmission_view(run), va.sea_view(run)
        return {
            "t": run.t,
            "panel": {"u": pd.u.ravel()[::29], "peak": pd.peak, "shaker": pd.shaker, "kind": pd.kind.value},
            "slice": {
                "x": sd.x,
                "z": sd.z,
                "p": None if sd.p is None else sd.p.ravel()[::7],
                "peak": sd.peak,
                "section": line(sd.section),
                "section_peak": sd.section_peak,
                "incoming": sd.incoming,
                "caption": sd.caption,
            },
            "free_body": {"arrows": [[a.name, a.value] for a in fb.arrows], "net": fb.net.value, "scale": fb.scale},
            "trace": {
                "amplitude": line(tv.amplitude),
                "span": list(tv.span),
                "marks": list(tv.marks),
                "settled_at": tv.settled_at,
            },
            "readout": va.readout(run),
            "radiation": {"current": line(rv.current), "earlier": line(rv.earlier), "fc": rv.fc, "note": rv.note},
            "transmission": {
                "current": line(tr.current),
                "earlier": line(tr.earlier),
                "coincidence": tr.coincidence,
                "note": tr.note,
            },
            "sea": {
                "eta_current": line(sv.eta_current),
                "eta_earlier": line(sv.eta_earlier),
                "power_in": line(sv.power_in),
                "radiated": line(sv.radiated),
                "note": sv.note,
            },
        }

    s = va.AcousticsState("", "")
    run = va.live(s)
    env = va.Envelope()
    out: dict = {"rest": panels(run, env)}
    while not run.landed and run.t < 3.0:
        run.advance(0.002)
        env.sample(run)
    field = run.slice(None if run.landed_phasors is None else run.landed_phasors)
    out["landed"] = panels(run, env, field, run.landed_hz)
    s2 = replace(s, freq=630.0)
    va.configure(run, s2)
    run.advance(0.002)
    env.sample(run)
    out["moved"] = panels(run, env, field, 500.0)
    s3 = replace(s2, kind=Kind.SOUND, angle=45.0, freq=2000.0, thickness=6.0, material="Aluminum")
    va.configure(run, s3)
    while not run.landed and run.t < 6.0:
        run.advance(0.002)
        env.sample(run)
    out["sound"] = panels(run, env)
    glass = va.panel(replace(s, material="Glass", thickness=8.0, loss=0.02))
    maid, wave = va._radiation_curves(glass)
    mass, oblique, fieldtl = va._transmission_curves(glass, 30.0)
    eta_rad, p_inf, w_sea = va._sea_curves(glass)
    out["curves"] = {
        "f": va._F,
        "maidanik": maid,
        "wave": wave,
        "mass": mass,
        "oblique": oblique,
        "field": fieldtl,
        "eta_rad": eta_rad,
        "p_inf": p_inf,
        "w_sea": w_sea,
    }
    out["sweep"] = list(va.SWEEP)
    return plain(out)


def acoustics_problems() -> dict:
    """Vibro-acoustics' practice problems (`course/acoustics_trials.PROBLEMS`)."""
    from vib_tutorial.course.acoustics_trials import PROBLEMS
    from vib_tutorial.view_models.acoustics import AcousticsState

    cases = _problems(PROBLEMS, lambda setup: AcousticsState("", "", **setup), digits=9)
    return {"about": "Vibro-acoustics' practice problems (course/acoustics_trials.PROBLEMS)", "cases": cases}


def duffing() -> dict:
    """`core/duffing.py` on four oscillators (hardening, softening, linear, Ueda's) and the pumped ones: their
    properties; the steady amplitudes, their stability and lags at a few frequencies; the response curve (its pieces
    every 7th point, folds, tip, peak and band) and the linear response; a gap's stiffness; the tongue, the half-
    harmonic amplitudes, lags and curve; a coarse Floquet chart; a drive planned across its legs' ends against
    `advance`; each preset's simulator run 4 s in 0.5 s calls (its state and step, the last call's samples every 9th,
    every cycle), the escape preset to its runaway; and the hardening and pumped sweeps' measured jumps."""
    from vib_tutorial.core import duffing as du

    oscs = {
        "hardening": du.Duffing(),
        "softening": du.Duffing(damping=0.8, cubic=-2e4, force=1.25),
        "linear": du.Duffing(cubic=0.0),
        "ueda": du.Duffing(stiffness=0.0, damping=0.05, cubic=1.0, force=7.5),
        "pumped": du.Duffing(force=0.0, pump=0.3, noise=1e-3),
        "pumped_linear": du.Duffing(cubic=0.0, force=0.0, pump=0.3, noise=1e-3),
        "pumped_soft": du.Duffing(damping=0.5, cubic=-2e4, force=0.0, pump=0.4),
    }
    amps = [0.0, 0.004, 0.01, 0.03]
    freqs = [1.0, 2.9, 3.6, 4.0, 4.4, 6.0]

    def curve(c) -> dict:
        return {
            "pieces": [
                {"f": f[::7], "a": a[::7], "n": f.size, "last": [f[-1], a[-1]], "stable": s} for f, a, s in c.pieces
            ]
            if c.pieces
            else [],
            "folds": [[fo.freq_hz, fo.amplitude, fo.lands_at] for fo in c.folds],
            "tip": c.tip,
            "peak": c.peak,
            "band": c.band(),
        }

    cases = {}
    for name, osc in oscs.items():
        steady = []
        for f in freqs:
            a, stable = du.amplitudes(osc, f)
            steady.append({"f": f, "a": a, "stable": stable, "lag": [du.steady_phase(osc, f, x) for x in a]})
        pumped = osc.pump > 0
        cases[name] = plain(
            {
                "osc": dataclasses.asdict(osc),
                "natural_hz": osc.natural_hz,
                "zeta": osc.zeta,
                "escape": osc.escape,
                "restoring": [osc.restoring(x) for x in amps],
                "potential": [osc.potential(x) for x in amps],
                "kappa": [osc.kappa(x) for x in amps],
                "backbone_hz": [osc.backbone_hz(x) for x in amps],
                "amplitude_of": [osc.amplitude_of(e) for e in (0.0, 1e-3, 0.05, 2.0)],
                "steady": steady,
                "curve": curve(du.response_curve(osc, 7.0, points=200)),
                "linear": du.linear_response(osc, np.array(freqs)),
                "tongue": du.tongue_hz(osc),
                "parametric": [
                    {
                        "f": f,
                        "a": du.parametric_amplitudes(osc, f)[0],
                        "stable": du.parametric_amplitudes(osc, f)[1],
                        "lag": [du.parametric_phase(osc, f, x) for x in du.parametric_amplitudes(osc, f)[0]],
                    }
                    for f in (5.0, 6.0, 6.4, 7.0, 8.0)
                ]
                if pumped
                else [],
                "parametric_curve": curve(du.parametric_curve(osc, 10.0, 200)) if pumped else None,
            }
        )
    drive = du.Drive(freq_hz=3.0, start_hz=2.0, end_hz=6.0, sweep_time=0.37)
    drive.start(du.Sweep.UP_DOWN)
    legs, dphi, freqs_planned = drive.plan(0.01, 100)
    plan = {"legs": legs, "dphi": dphi, "freqs": freqs_planned, "after": dataclasses.asdict(drive)}
    stepped = du.Drive(freq_hz=3.0, start_hz=2.0, end_hz=6.0, sweep_time=0.37)
    stepped.start(du.Sweep.UP_DOWN)
    plan["advance"] = [stepped.advance(0.01) for _ in range(100)]
    plan["advanced"] = dataclasses.asdict(stepped)

    runs = {}
    for p in du.PRESETS:
        sim = du.DuffingSimulator(
            p.osc, du.Drive(freq_hz=p.freq_hz, start_hz=p.start_hz, end_hz=p.end_hz, sweep_time=p.sweep_time)
        )
        sim.drive.start(p.mode)
        cycles = []
        s = None
        for _ in range(8):
            s = sim.advance(0.5)
            cycles += s.cycles
        runs[p.name] = plain(
            {
                "t": sim.t,
                "x": sim.x,
                "v": sim.v,
                "escaped": sim.escaped,
                "turned": sim.turned,
                "phase": sim.drive.phase,
                "freq_hz": sim.drive.freq_hz,
                "h": sim.step_size(),
                "energy": sim.energy,
                "tip": sim._tip,
                "last": {k: getattr(s, k)[::9] for k in ("t", "x", "v", "force", "freq_hz", "phase")},
                "cycles": [[c.t, c.freq_hz, c.amplitude, c.lag, c.x, c.v, c.half] for c in cycles],
                "legs": [c.leg for c in cycles],
            }
        )
        if p.name.startswith("Escape"):
            # it parts from the saddle by round-off near 100 s, so only whether it escaped and roughly when
            while not sim.escaped and sim.t < 200.0:
                sim.advance(5.0)
            runs[p.name]["escaped_in"] = [sim.escaped, 90.0 < sim.t < 130.0]
    start = du.DuffingSimulator(du.Duffing(), du.Drive(freq_hz=4.0))
    start.drive.phase = 1.1
    start.start_on(0.03)
    on = [start.x, start.v]
    start.set_system(du.Duffing(force=0.0, pump=0.3))
    start.start_on(0.02, half=True)
    on += [start.x, start.v]

    def swept(osc, lo, hi, time, mode):
        sim = du.DuffingSimulator(osc, du.Drive(start_hz=lo, end_hz=hi, sweep_time=time))
        sim.drive.start(mode)
        cycles = []
        while sim.t < 2 * time - 1e-9 and not sim.escaped:
            cycles += sim.advance(min(5.0, 2 * time - sim.t)).cycles
        return cycles

    hard = swept(du.Duffing(), 2.0, 6.0, 60.0, du.Sweep.UP_DOWN)
    pump = swept(du.Duffing(force=0.0, pump=0.3, noise=1e-2), 5.0, 8.0, 60.0, du.Sweep.DOWN_UP)
    jumps = {
        "hardening": [du.measured_jump(hard, "up"), du.measured_jump(hard, "down")],
        "pumped": [
            du.measured_jump(pump, "down", half=True, floor=1e-3),
            du.measured_jump(pump, "up", half=True, floor=1e-3),
        ],
        "cycles": [len(hard), len(pump)],
    }
    floquet = du.floquet_growth(0.025, np.linspace(0.6, 2.6, 9), np.array([0.0, 0.3, 0.6]), steps=400)
    gap = du.gap_stiffness(500.0, 0.002, np.array([0.001, 0.002, 0.003, 0.01, 0.1]))
    return {
        "about": "core/duffing.py: harmonic balance, the pump's tongue, Floquet, the drive, the simulator, jumps",
        "cases": {
            "oscillators": {"inputs": {"amplitudes": amps, "freqs": freqs}, "outputs": cases},
            "plan": {"inputs": {}, "outputs": plain(plan)},
            "runs": {"inputs": {}, "outputs": runs},
            "start_on": {"inputs": {}, "outputs": plain(on)},
            "jumps": {"inputs": {}, "outputs": plain(jumps)},
            "floquet": {"inputs": {}, "outputs": plain({"growth": floquet, "gap": gap})},
        },
    }


def live_duffing() -> dict:
    """`view_models/live_duffing.py`: scripts of what the reader does (driven, settled on a branch, a heavier mass and a
    stiffer spring as it runs, held and let go, put onto the upper branch, a sweep; plucked free; pumped from rest
    inside and outside the tongue), after each the clock, state, books, record's last row, cycles and what the tabs
    measure: the steady point, the pump's point, the backbone, the harmonics, the free body and the energy balance."""
    from dataclasses import replace

    from vib_tutorial.core.duffing import Sweep
    from vib_tutorial.view_models import live_duffing as ld

    def now(live, op) -> dict:
        t, y = live.record.t[: live.record.size], live.record.y[: live.record.size]
        s, pp, bb, hh = ld.steady(live), ld.pump_point(live), ld.backbone(live), ld.harmonics(live)
        fb = ld.free_body(live)
        ev = ld.energy_view(t, y)
        return plain(
            {
                "op": op,
                "t": live.t,
                "x": live.x,
                "v": live.v,
                "phase": live.phase,
                "freq_hz": live.freq_hz,
                "sweeping": live.sweeping,
                "escaped": live.escaped,
                "force": live.force_now,
                "h": live.sim.step_size(),
                "changed_at": live.changed_at,
                "edits": list(live.edits),
                "records": live.record.size,
                "last": y[-1] if y.size else [],
                "cycles": len(live.cycles),
                "last_cycle": [live.cycles[-1].amplitude, live.cycles[-1].half] if live.cycles else [],
                "steady": [s.freq_hz, s.amplitude, s.half] if s else None,
                "pump_point": [pp.ratio, pp.depth, pp.grows, pp.rate] if pp else None,
                "backbone": {"a": bb.amplitude, "f": bb.freq_hz} if bb else None,
                "harmonics": {"a": hh.amplitudes, "periods": hh.periods} if hh else None,
                "free_body": [[a.name, a.value] for a in fb.arrows] + [[fb.net.name, fb.net.value, fb.scale]],
                "energy": [[r.name, r.value] for r in ev.rows] + [ev.text] if ev else None,
            }
        )

    def run(live, seconds, chunk=0.5):
        for _ in range(round(seconds / chunk)):
            live.advance(chunk)

    scripts = {}
    live = ld.LiveDuffing()
    out = [now(live, "rest")]
    run(live, 20.0)
    out.append(now(live, "driven 20 s"))
    live.set_params(replace(live.params, mass=1.3))
    out.append(now(live, "heavier"))
    run(live, 3.0)
    live.set_params(replace(live.params, mass=1.0, stiffness=450.0))
    out.append(now(live, "lighter, stiffer"))
    run(live, 3.0)
    live.hold(0.02)
    out.append(now(live, "held"))
    live.advance(1.0)
    live.let_go()
    run(live, 2.0)
    out.append(now(live, "let go"))
    live.set_params(ld.Params())
    live.set_excitation(replace(live.excitation, freq_hz=4.0))
    run(live, 25.0)
    out.append(now(live, "4 Hz"))
    from vib_tutorial.core.duffing import amplitudes

    live.start_on(float(amplitudes(live.sim.osc, 4.0)[0][-1]))
    run(live, 25.0)
    out.append(now(live, "upper branch"))
    live.sweep(Sweep.UP, 3.0, 5.0, 10.0)
    run(live, 6.0)
    out.append(now(live, "sweeping"))
    run(live, 6.0)
    out.append(now(live, "swept"))
    live.reset()
    out.append(now(live, "reset"))
    scripts["drive"] = out

    live = ld.LiveDuffing(excitation=ld.Excitation(mode=ld.FREE))
    live.hold(0.03)
    live.let_go()
    out = [now(live, "plucked")]
    run(live, 6.0)
    out.append(now(live, "ringing"))
    live.set_params(replace(live.params, cubic=-2e4))
    run(live, 2.0)
    out.append(now(live, "softened"))
    scripts["free"] = out

    out = []
    for f in (6.2, 8.0):
        live = ld.LiveDuffing(excitation=ld.Excitation(mode=ld.PUMP, freq_hz=f))
        run(live, 30.0, 1.0)
        out.append(now(live, f"pumped at {f} Hz"))
    live = ld.LiveDuffing(ld.Params(cubic=0.0), ld.Excitation(mode=ld.PUMP, pump=0.5, freq_hz=6.37))
    while not live.escaped and live.t < 120.0:
        live.advance(2.0)
    out.append(now(live, "linear, run away"))
    scripts["pump"] = out
    return {
        "about": "view_models/live_duffing.py: scripted runs, after each the state, books and what the tabs measure",
        "cases": {k: {"inputs": {}, "outputs": v} for k, v in scripts.items()},
    }


def duffing_views() -> dict:
    """`view_models/duffing.py`'s panels: `info` on six states; harmonic balance's `response` driven, softening and
    pumped (every 7th point of each curve, its length, the folds and the top); scripted live runs, a panel's inputs
    gathered as the page gathers them (steady points landed in a `Dwell` after each 0.5 s, pump points kept): held
    at 4 Hz with the theory, then on a lighter mass; swept up and down; plucked free; pumped inside the tongue and a
    linear spring pumped to its runaway; a softening spring let go past its hilltop; at each the response, phase and
    chart views and the readout. Then the readout at rest and held, `steady_states`, and Floquet's `chart` at two
    damping ratios (every 17th cell)."""
    from dataclasses import replace

    from vib_tutorial.core.duffing import Sweep
    from vib_tutorial.view_models import duffing as vd
    from vib_tutorial.view_models import live_duffing as ld

    def curve(c, every=7) -> dict:
        return {"x": c.x[::every], "y": c.y[::every], "n": len(c.x)}

    def response(r) -> dict:
        return {
            "stable": curve(r.stable),
            "unstable": curve(r.unstable),
            "linear": curve(r.linear),
            "backbone": curve(r.backbone),
            "jumps": curve(r.jumps, 1),
            "y_top": r.y_top,
            "folds": [[f.freq_hz, f.amplitude, f.lands_at] for f in r.curve.folds],
        }

    def run(state, script) -> dict:
        live = ld.LiveDuffing(state.params(), state.excitation())
        dwell, points = ld.Dwell(), []
        out = []
        for op, arg in script:
            if op == "run":
                for _ in range(round(arg / 0.5)):
                    live.advance(0.5)
                    s = ld.steady(live)
                    if s is not None:
                        dwell.land(s)
                    p = ld.pump_point(live)
                    if p is not None and (not points or points[-1] != p):
                        points.append(p)
            elif op == "sweep":
                live.sweep(arg, *vd.span(state), 30.0)
            elif op == "pluck":
                live.hold(arg)
                live.let_go()
            elif op == "hold":
                live.hold(arg)
            elif op == "params":
                state = replace(state, **arg)
                live.set_params(state.params())
            elif op == "look":
                key = ld._key(live)
                bone = ld.backbone(live)
                rv = vd.response_view(state, dwell.current(key), dwell.earlier(key), live.cycles, bone, live.freq_hz)
                y = live.record.y[: live.record.size]
                harm = ld.harmonics(live)
                sec = vd.section(live.cycles, live.changed_at)
                pv = vd.phase_view(y[-400:, 0], y[-400:, 1], sec, harm)
                cv = vd.chart_view(state, points, live.freq_hz)
                last = dwell.current(key)[-1] if dwell.current(key) else None
                out.append(
                    plain(
                        {
                            "op": arg,
                            "t": live.t,
                            "response": {
                                "points": curve(rv.points, 1),
                                "earlier": curve(rv.earlier, 1),
                                "up": curve(rv.up),
                                "down": curve(rv.down),
                                "bone": curve(rv.bone, 1),
                                "now": curve(rv.now, 1),
                                "theory": response(rv.theory) if rv.theory else None,
                                "x_span": list(rv.x_span),
                                "y_span": list(rv.y_span),
                                "y_label": rv.y_label,
                                "legend": list(rv.legend),
                                "note": rv.note,
                            },
                            "phase": {"path": curve(pv.path, 13), "section": curve(pv.section, 1), "note": pv.note},
                            "chart": {
                                "grew": curve(cv.grew, 1),
                                "stayed": curve(cv.stayed, 1),
                                "now": curve(cv.now, 1),
                                "note": cv.note,
                            },
                            "readout": vd.readout(
                                state,
                                live.t,
                                live.freq_hz,
                                live.sweeping,
                                live.cycles,
                                last,
                                live.escaped,
                                live.held is not None,
                            ),
                        }
                    )
                )
        return out

    T = vd.DuffingTrial
    states = {
        "default": T("", ""),
        "softening": T("", "", damping=0.8, cubic=-2e4, force=1.25),
        "free": T("", "", mode=ld.FREE),
        "pump": T("", "", mode=ld.PUMP, freq_hz=6.366),
        "no spring": T("", "", stiffness=0.0, damping=0.314, cubic=39.5, force=296.0, freq_hz=1.0),
        "weak pump": T("", "", mode=ld.PUMP, pump=0.005, freq_hz=6.366),
    }
    out: dict = {"info": {k: vd.info(s) for k, s in states.items()}}
    out["response"] = {
        "default": response(vd.response(states["default"].oscillator(), (2.0, 6.0), False)),
        "softening": response(vd.response(states["softening"].oscillator(), (1.5, 4.5), False)),
        "pump": response(vd.response(states["pump"].oscillator(), (5.0, 8.0), True)),
        "linear pump": response(vd.response(replace(states["pump"], cubic=0.0).oscillator(), (5.0, 8.0), True)),
    }
    theory = replace(states["default"], freq_hz=4.0, theory=True)
    out["runs"] = {
        "held": run(
            theory, [("run", 25.0), ("look", "4 Hz"), ("params", {"mass": 0.9}), ("run", 5.0), ("look", "lighter")]
        ),
        "swept": run(
            replace(states["default"], theory=True),
            [("sweep", Sweep.UP_DOWN), ("run", 40.0), ("look", "up"), ("run", 20.0), ("look", "down")],
        ),
        "free": run(replace(states["free"], theory=True), [("pluck", 0.05), ("run", 4.0), ("look", "plucked")]),
        "pump": run(replace(states["pump"], theory=True), [("run", 30.0), ("look", "pumped")]),
        "runaway": run(
            T("", "", mode=ld.PUMP, cubic=0.0, pump=0.5, freq_hz=6.37), [("run", 14.0), ("look", "runaway")]
        ),
        "hilltop": run(T("", "", mode=ld.FREE, cubic=-4e4), [("pluck", 0.102), ("run", 2.0), ("look", "over")]),
        "held hand": run(states["default"], [("look", "rest"), ("hold", 0.01), ("look", "held")]),
        "weak": run(states["weak pump"], [("run", 1.0), ("look", "weak")]),
    }
    out["steady_states"] = {
        "drive": [list(a) for a in vd.steady_states(states["default"], 4.0)],
        "pump": [list(a) for a in vd.steady_states(states["pump"], 6.6)],
    }
    charts = {}
    for z in (0.025, 0.1):
        c = vd.chart(z)
        charts[str(z)] = {"growth": c.growth.ravel()[::17], "rect": list(c.rect), "tongue": curve(c.tongue, 1)}
    out["chart"] = charts
    return plain(out)


def duffing_problems() -> dict:
    """Duffing & Mathieu's practice problems (`course/duffing_trials.PROBLEMS`)."""
    from vib_tutorial.course.duffing_trials import PROBLEMS
    from vib_tutorial.view_models.duffing import DuffingTrial

    cases = _problems(PROBLEMS, lambda setup: DuffingTrial("", "", **setup), digits=9)
    return {"about": "Duffing & Mathieu's practice problems (course/duffing_trials.PROBLEMS)", "cases": cases}


def fluid() -> dict:
    """`core/added_mass.py` and `core/sloshing.py` as the Fluid–structure page uses them: a sphere's and a
    cylinder's added mass open and walled, the wet frequency, the flow about a walled cylinder on a small grid; a
    tank's slosh frequencies, masses, rigid mass and effective mass; a damper's masses, mass ratio, loaded frequency,
    response and peak, Den Hartog's tuning."""
    from vib_tutorial.core import added_mass as am
    from vib_tutorial.core import sloshing as sl

    bodies = {}
    for shape in am.Shape:
        for outer in (math.inf, 0.08, 0.051):
            b = am.Body(shape=shape, radius=0.05, density=2700.0, fluid=am.WATER, outer=outer)
            bodies[f"{shape.name} {outer}"] = [b.volume, b.mass, b.coefficient, b.added_mass]
    x = np.linspace(-0.12, 0.12, 9)
    fl = am.flow(am.Body(radius=0.05, outer=0.1), x, x)
    flow = {"u": fl.u, "v": fl.v, "stream": fl.stream, "contours": fl.contours}
    fs = am.flow(am.Body(shape=am.Shape.SPHERE, radius=0.05), x, x)
    flow["sphere"] = {"u": fs.u, "v": fs.v, "stream": fs.stream, "contours": fs.contours}
    tanks = {}
    for t in (sl.Tank(), sl.Tank(2.0, 0.4, 2.0), sl.Tank(1.0, 0.05, 0.5), sl.Tank(1.0, 3.0, 1.0)):
        n = np.arange(1, 8)
        tanks[f"{t.length} {t.depth} {t.breadth}"] = {
            "liquid": t.liquid_mass,
            "k": sl.wavenumber(t, n),
            "omega": sl.slosh_omega(t, n),
            "f1": sl.slosh_frequency(t, 1),
            "m": sl.slosh_mass(t, n),
            "rigid": sl.rigid_mass(t),
            "effective": sl.effective_mass(t, np.array([0.0, 0.3, 0.6, 2.0]), 0.02, 50),
        }
    structure = sl.Structure()
    dampers = {}
    for depth, count, zeta in ((0.4, 1, 0.05), (0.2, 3, 0.1), (0.6, 1, 0.005)):
        d = sl.Damper(sl.Tank(2.0, depth, 2.0), count, zeta)
        f = sl.response_band(structure, 40)
        dampers[f"{depth} {count} {zeta}"] = {
            "masses": d.masses,
            "omegas": d.omegas,
            "rigid": d.rigid,
            "liquid": d.liquid,
            "mu": sl.mass_ratio(structure, d),
            "loaded": sl.loaded_frequency(structure, d),
            "band": f,
            "response": sl.damper_response(structure, d, f),
            "peak": sl.peak(structure, d, 300),
        }
    f = sl.response_band(structure, 40)
    alone = {"response": sl.damper_response(structure, None, f), "peak": sl.peak(structure, None, 300)}
    return {
        "about": "core/added_mass.py and core/sloshing.py: added masses, the flow, a tank's modes, a damper",
        "cases": {
            "bodies": {"inputs": {}, "outputs": plain(bodies)},
            "wet": {"inputs": {}, "outputs": [am.wet_frequency(2.0, 10.0, 3.0), am.wet_frequency(5.0, 1.0, 0.0)]},
            "flow": {"inputs": plain({"x": x}), "outputs": plain(flow)},
            "tanks": {"inputs": {}, "outputs": plain(tanks)},
            "dampers": {"inputs": {}, "outputs": plain(dampers)},
            "alone": {"inputs": {}, "outputs": plain(alone)},
            "den_hartog": {"inputs": {}, "outputs": [list(sl.den_hartog(mu)) for mu in (0.01, 0.05, 0.2)]},
        },
    }


def live_fluid() -> dict:
    """`view_models/live_fluid.py`: scripts of what the reader does with each body (the cylinder plucked in water,
    walled, in air, made heavier and stiffer as it runs, driven; the held tank's surface tipped and let go, the tank
    refilled as it sloshes; the tank on its structure driven to a steady dwell, its mass changed, held and let go),
    after each the clock, state, books, record's last row and what the tabs measure: the ring, the added mass's and
    slosh's points, the dwell, the surface, the free body and the energy balance."""
    from dataclasses import replace

    from vib_tutorial.view_models import live_fluid as lf

    def tidy(values):
        """Books below 1e-9 of the largest as zero: a held run's refill is round-off, its digits the BLAS's."""
        named = isinstance(values, dict)
        vs = list(values.values()) if named else list(values)
        top = max((abs(v) for v in vs), default=0.0)
        vs = [0.0 if abs(v) < 1e-9 * top else v for v in vs]
        return dict(zip(values, vs)) if named else vs

    def last(Y):
        """The record's last row, its books (kinetic energy on) tidied likewise."""
        if not Y.size:
            return []
        row = [float(v) for v in Y[-1]]
        row[8:17] = tidy(row[8:17])
        return row

    def now(live, op) -> dict:
        t, _ = live.since_change()
        T, Y = live.record.t[: live.record.size], live.record.y[: live.record.size]
        r, ap, sp, dw = lf.ring(live), lf.added_point(live), lf.slosh_point(live), lf.dwell(live)
        fb = lf.free_body(live)
        ev = lf.energy_view(T, Y)
        xs, eta = lf.surface(live.params, live.heights, 9)
        return plain(
            {
                "op": op,
                "t": live.t,
                "x": live.x,
                "v": live.v,
                "z": live.z,
                "wall": live.wall,
                "heights": live.heights,
                "force": live.force_now,
                "walls": live.walls_now(),
                "h": live.step_size(),
                "changed_at": live.changed_at,
                "edits": list(live.edits),
                "records": live.record.size,
                "since": len(t),
                "last": last(Y),
                "books": tidy(live.books),
                "stored": list(live.stored()),
                "ring": [r.natural_hz, r.zeta] if r else None,
                "added": [ap.natural_hz, ap.added, ap.coefficient, ap.frequency_ratio, ap.density_ratio]
                if ap
                else None,
                "slosh": [sp.natural_hz, sp.ratio] if sp else None,
                "dwell": [dw.freq_hz, dw.ratio] if dw else None,
                "surface": [xs, eta],
                "free_body": [[a.name, a.value] for a in fb.arrows] + [[fb.net.name, fb.net.value, fb.scale]],
                "energy": [[r.name, v] for r, v in zip(ev.rows, tidy([r.value for r in ev.rows]))] + [ev.text]
                if ev
                else None,
            }
        )

    def run(live, seconds, chunk=0.5):
        for _ in range(round(seconds / chunk)):
            live.advance(chunk)

    scripts = {}
    live = lf.LiveFluid()
    out = [now(live, "rest")]
    live.hold("body", 0.01)
    out.append(now(live, "held"))
    live.let_go()
    run(live, 3.0)
    out.append(now(live, "plucked in water"))
    live.set_params(replace(live.params, gap_ratio=1.5))
    run(live, 3.0)
    out.append(now(live, "walled"))
    live.set_params(replace(live.params, gap_ratio=math.inf, fluid=lf.AIR))
    out.append(now(live, "in air"))
    run(live, 3.0)
    out.append(now(live, "ringing in air"))
    live.set_params(replace(live.params, density=12000.0, stiffness=2e4))
    run(live, 2.0)
    out.append(now(live, "heavier, stiffer"))
    live.set_params(replace(live.params, density=3000.0, damping=20.0))
    run(live, 2.0)
    out.append(now(live, "lighter, damped"))
    live.set_excitation(lf.Excitation(mode=lf.DRIVE, force=50.0, freq_hz=2.0))
    run(live, 4.0)
    out.append(now(live, "driven"))
    live.reset()
    out.append(now(live, "reset"))
    scripts["cylinder"] = out

    live = lf.LiveFluid(lf.Params(body=lf.TANK_HELD))
    live.hold("surface", 0.02)
    out = [now(live, "surface held")]
    live.let_go()
    run(live, 12.0)
    out.append(now(live, "sloshing"))
    live.set_params(replace(live.params, depth=0.2))
    run(live, 20.0)
    out.append(now(live, "shallower"))
    live.set_params(replace(live.params, screens=0.15, breadth=1.0))
    run(live, 4.0)
    out.append(now(live, "screens, narrower"))
    live.set_excitation(lf.Excitation(mode=lf.DRIVE))
    run(live, 1.0)
    out.append(now(live, "driven, but held tanks aren't"))
    scripts["tank held"] = out

    live = lf.LiveFluid(lf.Params(body=lf.TANK_ON), lf.Excitation(mode=lf.DRIVE, force=500.0, freq_hz=0.45))
    out = []
    run(live, 120.0, 2.0)
    out.append(now(live, "driven 120 s"))
    run(live, 120.0, 2.0)
    out.append(now(live, "driven 240 s"))
    live.set_params(replace(live.params, structure_mass=14000.0))
    run(live, 4.0)
    out.append(now(live, "heavier structure"))
    live.set_params(replace(live.params, structure_mass=8000.0, structure_hz=0.6, depth=0.3))
    run(live, 4.0)
    out.append(now(live, "lighter, stiffer, less water"))
    live.hold("body", 0.05)
    out.append(now(live, "held"))
    live.hold("surface", 0.03)
    out.append(now(live, "surface held"))
    live.let_go()
    live.set_excitation(lf.Excitation(mode=lf.FREE))
    run(live, 20.0)
    out.append(now(live, "let go, free"))
    live.set_params(replace(live.params, depth=0.0))
    run(live, 4.0)
    out.append(now(live, "emptied"))
    live.set_params(replace(live.params, body=lf.CYLINDER))
    out.append(now(live, "switched to the cylinder"))
    scripts["tank on"] = out
    return {
        "about": "view_models/live_fluid.py: scripted runs, after each the state, books and what the tabs measure",
        "cases": {k: {"inputs": {}, "outputs": v} for k, v in scripts.items()},
    }


def fluid_views() -> dict:
    """`view_models/fluid.py`'s panels: `info` and `strip_label` on seven states; scripted live runs, points landed
    as the page lands them (a ring's once a change, a dwell's kept up to date, measured every 0.5 s): the cylinder
    plucked in water, in a pipe and in air with the theory; the held tank tapped at two depths; the tank on its
    structure driven at two frequencies, then on a heavier structure; at each the three tabs' views and the readout
    as the page shows it (`moving` from the stored energy, the point landed since the last change). Then the readout
    held and at rest, and `damper_span`."""
    from dataclasses import replace

    from vib_tutorial.view_models import fluid as vf
    from vib_tutorial.view_models import live_fluid as lf

    def curve(c, every=1) -> dict:
        return {"x": c.x[::every], "y": c.y[::every]} if c is not None else None

    def run(state, script) -> dict:
        live = lf.LiveFluid(state.params(), state.excitation())
        landed, landed_from, measured_at = vf.Landed(), None, -1.0
        out = []

        def measure():
            nonlocal landed_from, measured_at
            if live.held is not None or live.t - measured_at < 0.5:
                return
            measured_at = live.t
            body = live.params.body
            if landed_from == live.changed_at and body != lf.TANK_ON:
                return
            point = (
                lf.added_point(live)
                if body == lf.CYLINDER
                else lf.slosh_point(live)
                if body == lf.TANK_HELD
                else lf.dwell(live)
            )
            last = landed.last()
            if (
                isinstance(point, lf.DwellPoint)
                and isinstance(last, lf.DwellPoint)
                and landed_from == live.changed_at
                and abs(point.ratio - last.ratio) <= 1e-5 * last.ratio
            ):
                return
            if point is not None:
                landed.land(point)
                landed_from = live.changed_at

        for op, arg in script:
            if op == "run":
                for _ in range(round(arg / 0.25)):
                    live.advance(0.25)
                    measure()
            elif op == "pluck":
                live.hold("body", arg)
                live.let_go()
            elif op == "tap":
                live.hold("surface", arg)
                live.let_go()
            elif op == "hold":
                live.hold("body", arg)
            elif op == "state":
                state = replace(state, **arg)
                live.set_params(state.params())
                live.set_excitation(state.excitation())
            elif op == "look":
                av = vf.added_view(state, landed.added)
                sv = vf.slosh_view(state, landed.slosh)
                dv = vf.damper_view(state, landed.dwell, lf._key(live))
                fresh = landed.last() if landed_from == live.changed_at else None
                moving = sum(live.stored()) > 1e-12
                out.append(
                    plain(
                        {
                            "op": arg,
                            "t": live.t,
                            "added": {
                                "coefficient": curve(av.coefficient),
                                "ratio": curve(av.ratio),
                                "ratio_other": curve(av.ratio_other),
                                "fritz": curve(av.fritz, 9),
                                "open_line": curve(av.open_line),
                                "ratio_curve": curve(av.ratio_curve, 9),
                                "gap_now": av.gap_now,
                                "density_now": av.density_now,
                                "note": av.note,
                            },
                            "slosh": {
                                "points": curve(sv.points),
                                "other": curve(sv.other),
                                "exact": curve(sv.exact, 9),
                                "shallow": curve(sv.shallow, 9),
                                "deep": curve(sv.deep),
                                "depth_now": sv.depth_now,
                                "note": sv.note,
                            },
                            "damper": {
                                "points": curve(dv.points),
                                "earlier": curve(dv.earlier),
                                "with_tank": curve(dv.with_tank, 13),
                                "bare": curve(dv.bare, 13),
                                "hartog": curve(dv.hartog),
                                "freq_now": dv.freq_now,
                                "x_span": list(dv.x_span),
                                "legend": list(dv.legend),
                                "note": dv.note,
                            },
                            "readout": vf.readout(state, live.t, live.held is not None, moving, fresh),
                        }
                    )
                )
        return out

    T = vf.FluidTrial
    states = {
        "default": T("", ""),
        "air": T("", "", fluid=lf.AIR),
        "pipe": T("", "", walled=True, ratio=1.05),
        "other fluid": T("", "", fluid=850.0, walled=True, ratio=1.5),
        "held": T("", "", body=lf.TANK_HELD),
        "empty": T("", "", body=lf.TANK_HELD, depth=0.0),
        "on": T("", "", body=lf.TANK_ON, mode=lf.DRIVE),
    }
    out: dict = {
        "info": {k: vf.info(s) for k, s in states.items()},
        "strip_label": {k: vf.strip_label(s) for k, s in states.items()},
    }
    theory = replace(states["default"], theory=True)
    out["runs"] = {
        "cylinder": run(
            theory,
            [
                ("look", "rest"),
                ("pluck", 0.02),
                ("run", 3.0),
                ("look", "in water"),
                ("state", {"walled": True, "ratio": 1.5}),
                ("run", 4.0),
                ("look", "in a pipe"),
                ("state", {"walled": False, "fluid": lf.AIR, "density": 500.0}),
                ("run", 3.0),
                ("look", "light, in air"),
                ("hold", 0.01),
                ("look", "held"),
            ],
        ),
        "tank held": run(
            replace(states["held"], theory=True),
            [
                ("look", "rest"),
                ("tap", 0.02),
                ("run", 12.0),
                ("look", "sloshing"),
                ("state", {"depth": 0.1}),
                ("run", 2.0),
                ("look", "draining"),
                ("tap", 0.01),
                ("run", 30.0),
                ("look", "shallow"),
                ("state", {"length": 1.0}),
                ("tap", 0.01),
                ("run", 12.0),
                ("look", "shorter"),
                ("state", {"depth": 0.0}),
                ("look", "empty"),
            ],
        ),
        "tank on": run(
            replace(states["on"], theory=True),
            [
                ("look", "rest"),
                ("run", 240.0),
                ("look", "0.5 Hz"),
                ("state", {"freq_hz": 0.45}),
                ("run", 2.0),
                ("look", "settling"),
                ("run", 238.0),
                ("look", "0.45 Hz"),
                ("state", {"structure_mass": 25.0}),
                ("run", 2.0),
                ("look", "heavier"),
                ("state", {"mode": lf.FREE}),
                ("pluck", 0.05),
                ("run", 2.0),
                ("look", "free"),
            ],
        ),
    }
    out["span"] = [
        list(vf.damper_span(states["on"], [])),
        list(vf.damper_span(replace(states["on"], freq_hz=0.2), [])),
        list(vf.damper_span(replace(states["on"], freq_hz=0.9), [])),
    ]
    return plain(out)


def fluid_problems() -> dict:
    """Fluid–structure's practice problems (`course/fluid_trials.PROBLEMS`)."""
    from vib_tutorial.course.fluid_trials import PROBLEMS
    from vib_tutorial.view_models.fluid import FluidTrial

    cases = _problems(PROBLEMS, lambda setup: FluidTrial("", "", **setup), digits=9)
    return {"about": "Fluid–structure's practice problems (course/fluid_trials.PROBLEMS)", "cases": cases}


def self_excited() -> dict:
    """`core/self_excited.py` where the page uses it: the belt's friction, rest, slope, ζ and onset at four speeds;
    galloping's onset, averaged net power and its branches; the wing's poles, modes by continuity, flutter and
    divergence speeds (steady, quasi-steady, and with its pitch's own damping); van der Pol's averaged amplitude; the
    cylinder's lock-in."""
    from vib_tutorial.core import self_excited as se

    belt = {}
    for V in (0.05, 0.1, 0.2, 0.3):
        b = se.Belt(speed=V)
        belt[str(V)] = [
            b.normal,
            b.mu(V),
            b.friction(V),
            b.friction(-V),
            b.friction(0.0),
            b.rest,
            b.slope,
            b.zeta,
            b.onset,
        ]
    belt["damped"] = se.Belt(damping=40.0).onset
    g = se.Galloping()
    a = np.array([0.01, 0.05, 0.1])
    speeds = np.linspace(0.5, 12.0, 24)
    branches = [[b.stable, b.amplitude] for b in se.galloping_branches(g, speeds)]
    flutter = {}
    for name, f in (
        ("steady", se.Flutter()),
        ("quasi", se.Flutter(quasi_steady=True)),
        ("pitch damped", se.Flutter(pitch_zeta=0.03, e=0.1)),
    ):
        fs, zs = f.modes(np.linspace(0.0, 40.0, 41))
        flutter[name] = {
            "poles": [f.poles(U) for U in (0.0, 10.0, 20.0)],
            "f": fs,
            "zeta": zs,
            "flutter": f.flutter_speed(),
            "divergence": f.divergence_speed(),
        }
    vdp = se.VanDerPol(1.0, 0.2, 0.01)
    out = {
        "belt": belt,
        "galloping": {
            "onset": g.onset,
            "force": [se.force_coefficient(x) for x in (0.0, 0.05, 0.1, 0.3)],
            "net": [g.net_power(a, U) for U in (0.0, 3.0, 6.0, 10.0)],
            "branches": branches,
        },
        "flutter": flutter,
        "vdp": [float(vdp.theory_amplitude(e)) for e in (-0.1, 0.2, 0.5)],
        "viv": se.Viv(0.05, freq_hz=1.0).lock_in_at,
    }
    return {
        "about": "core/self_excited.py: the belt, galloping, the wing's flutter, van der Pol and lock-in",
        "cases": {k: {"inputs": {}, "outputs": plain(v)} for k, v in out.items()},
    }


def live_self() -> dict:
    """`view_models/live_self.py`: scripts of what the reader does with each body (the belt tapped into stick-slip,
    made heavier, stiffer and faster, held and let go; the square section tapped into galloping, then the wind
    dropped below its onset; the cylinder locked in, then out; the wing tapped near flutter, made heavier and
    lighter), after each the clock, state, books, record's last row, cycles and what the tabs measure: the tap's
    onset point, the steady amplitude, the free body and the energy balance."""
    from dataclasses import replace

    from vib_tutorial.view_models import live_self as ls

    def tidy(values):
        """An energy row below 1e-9 of the largest as zero: its digits are round-off, the BLAS's."""
        top = max((abs(v) for v in values), default=0.0)
        return [0.0 if abs(v) < 1e-9 * top else v for v in values]

    def now(live, op) -> dict:
        t, y = live.record.t[: live.record.size], live.record.y[: live.record.size]
        o, a = ls.onset_point(live), ls.amplitude_point(live)
        cs = ls.cycles(live)
        fb = ls.free_body(live)
        ev = ls.energy_view(t, y)
        return plain(
            {
                "op": op,
                "t": live.t,
                "z": list(live.z),
                "stuck": live.stuck,
                "held": live.held,
                "h": live.step_size(),
                "changed_at": live.changed_at,
                "edits": list(live.edits),
                "records": live.record.size,
                "last": y[-1] if y.size else [],
                "cycles": len(cs),
                "last_cycle": [cs[-1].t, cs[-1].period, cs[-1].amplitude] if cs else [],
                "onset": [o.speed, list(o.freq_hz), list(o.zeta)] if o else None,
                "amplitude": [a.speed, a.amplitude, a.freq_hz] if a else None,
                "free_body": [[a.name, a.value] for a in fb.arrows] + [[fb.net.name, fb.net.value, fb.scale]],
                "energy": [[r.name, v] for r, v in zip(ev.rows, tidy([r.value for r in ev.rows]))] + [ev.text]
                if ev
                else None,
            }
        )

    def run(live, seconds, chunk=0.5):
        for _ in range(round(seconds / chunk)):
            live.advance(chunk)

    scripts = {}
    live = ls.LiveSelf()
    rest = live.params.rest
    out = [now(live, "rest")]
    live.hold(rest + 0.00004)
    live.let_go()
    run(live, 3.0)
    out.append(now(live, "tapped"))
    run(live, 20.0)
    out.append(now(live, "stick-slip"))
    live.set_params(replace(live.params, mass=1.3))
    out.append(now(live, "heavier"))
    run(live, 2.0)
    live.set_params(replace(live.params, mass=1.0, stiffness=500.0))
    out.append(now(live, "lighter, stiffer"))
    run(live, 2.0)
    live.set_params(replace(live.params, speed=0.3))
    run(live, 15.0)
    out.append(now(live, "faster"))
    live.hold(0.02)
    out.append(now(live, "held"))
    live.advance(1.0)
    live.let_go()
    run(live, 2.0)
    out.append(now(live, "let go"))
    live.reset()
    out.append(now(live, "reset"))
    scripts["belt"] = out

    live = ls.LiveSelf(ls.defaults(ls.GALLOP))
    live.hold(0.002)
    live.let_go()
    run(live, 5.0)
    out = [now(live, "tapped")]
    run(live, 150.0)
    out.append(now(live, "galloping"))
    live.set_params(replace(live.params, speed=3.0))
    run(live, 30.0)
    out.append(now(live, "below onset"))
    scripts["gallop"] = out

    live = ls.LiveSelf(ls.defaults(ls.VIV))
    run(live, 30.0)
    out = [now(live, "locked in")]
    live.set_params(replace(live.params, speed=0.4))
    run(live, 30.0)
    out.append(now(live, "faster current"))
    live.set_params(replace(live.params, mass=25.0))
    out.append(now(live, "heavier"))
    scripts["viv"] = out

    live = ls.LiveSelf(ls.defaults(ls.WING))
    live.hold(0.003)
    live.let_go()
    run(live, 3.0)
    out = [now(live, "tapped")]
    live.set_params(replace(live.params, speed=25.0))
    run(live, 20.0)
    out.append(now(live, "faster"))
    live.set_params(replace(live.params, mass=12.0))
    out.append(now(live, "heavier"))
    run(live, 1.0)
    live.set_params(replace(live.params, mass=9.0, x_cg=0.1))
    out.append(now(live, "lighter"))
    run(live, 1.0)
    out.append(now(live, "run on"))
    scripts["wing"] = out
    return {
        "about": "view_models/live_self.py: scripted runs, after each the state, books and what the tabs measure",
        "cases": {k: {"inputs": {}, "outputs": v} for k, v in scripts.items()},
    }


def self_views() -> dict:
    """`view_models/self_excited.py`'s panels: `info`, `strip_label` and `speed_label` on six states; scripted live
    runs, points landed as the page lands them (`native/app/src/self_page.rs`'s `_measure`: every 0.2 s of run, a tap's onset
    once it has rung and the swing once it's steady, once a change each), looked at in 0.1 s steps: the belt tapped
    into stick-slip, sped up to rest, with the theory, then heavier; the square section tapped below and above its
    onset with the theory; the cylinder locked in, then faster with the theory; the wing tapped at two speeds with the
    theory. At each the three tabs' views (the phase plane's path over its last eight periods, every 10th point) and
    the readout as the page shows it (`moving` the swing over the last 4 s past `REST` of its scale, the point landed
    since the last change)."""
    from dataclasses import replace

    from vib_tutorial.view_models import live_self as ls
    from vib_tutorial.view_models import self_excited as vs

    COL = ls.COL

    def curve(c, every=1) -> dict | None:
        return {"x": c.x[::every], "y": c.y[::every]} if c is not None else None

    def run(state, script) -> list:
        live = ls.LiveSelf(state.params())
        landed = vs.Landed()
        marks = {"measured": -1.0, "tapped": None, "onset": None, "amplitude": None, "landed": None}
        out = []

        def measure():
            if live.held is not None or live.t - marks["measured"] < 0.2:
                return
            marks["measured"] = live.t
            changed = live.changed_at
            got = False
            if marks["tapped"] == changed and marks["onset"] != changed:
                onset = ls.onset_point(live)
                if onset is not None:
                    landed.land_onset(onset)
                    marks["onset"] = changed
                    got = True
            if marks["amplitude"] != changed:
                swing = ls.amplitude_point(live)
                if swing is not None:
                    landed.land_amplitude(swing)
                    marks["amplitude"] = changed
                    got = True
            if got:
                marks["landed"] = changed

        for op, arg in script:
            if op == "run":
                for _ in range(round(arg / 0.1)):
                    live.advance(0.1)
                    measure()
            elif op == "tap":
                live.hold(live.params.rest + arg)
                live.let_go()
                marks["tapped"] = live.changed_at
            elif op == "state":
                state = replace(state, **arg)
                live.set_params(state.params())
            elif op == "look":
                p = live.params
                ov = vs.onset_view(state, landed.onsets)
                av = vs.amplitude_view(state, landed.amplitudes)
                t, y = live.since_change()
                keep = t >= live.t - vs.PHASE_PERIODS / p.natural_hz
                x, v = y[keep, COL["x"]] - p.rest, y[keep, COL["v"]]
                cycle = vs.last_cycle(v, y[keep, COL["fed"]], y[keep, COL["dissipated"]])
                pv = vs.phase_view(state, x, v, cycle)
                tt, yy = live.record.t[: live.record.size], live.record.y[: live.record.size]
                recent = yy[tt >= live.t - 4.0, COL["x"]] - p.rest
                moving = (float(np.abs(recent).max()) if recent.size else 0.0) > ls.REST * p.scale
                fresh = landed.last if marks["landed"] == live.changed_at else None
                out.append(
                    plain(
                        {
                            "op": arg,
                            "t": live.t,
                            "onset": {
                                "zeta": curve(ov.zeta),
                                "zeta_earlier": curve(ov.zeta_earlier),
                                "freq": curve(ov.freq),
                                "freq_earlier": curve(ov.freq_earlier),
                                "zeta_theory": [curve(c, 7) for c in ov.zeta_theory],
                                "freq_theory": [curve(c, 7) for c in ov.freq_theory],
                                "speed_now": ov.speed_now,
                                "x_span": list(ov.x_span),
                                "zeta_span": list(ov.zeta_span),
                                "freq_span": list(ov.freq_span),
                                "note": ov.note,
                            },
                            "amplitude": {
                                "amplitude": curve(av.amplitude),
                                "amplitude_earlier": curve(av.amplitude_earlier),
                                "ratio": curve(av.ratio),
                                "ratio_earlier": curve(av.ratio_earlier),
                                "stable": [curve(c, 7) for c in av.stable],
                                "unstable": [curve(c, 7) for c in av.unstable],
                                "onset": av.onset,
                                "strouhal": curve(av.strouhal),
                                "speed_now": av.speed_now,
                                "x_span": list(av.x_span),
                                "y_span": list(av.y_span),
                                "ratio_span": list(av.ratio_span),
                                "note": av.note,
                            },
                            "phase": {
                                "path": curve(pv.path, 10),
                                "points": len(pv.path.x),
                                "belt": curve(pv.belt),
                                "cycle": list(cycle) if cycle else None,
                                "note": pv.note,
                            },
                            "moving": moving,
                            "readout": vs.readout(state, live.t, live.held is not None, moving, live.stuck, fresh),
                        }
                    )
                )
        return out

    T = vs.SelfTrial
    states = {
        "belt": T("", ""),
        "slow belt": T("", "", speed=0.02, static=0.5, kinetic=0.2),
        "gallop": T("", "", body=ls.GALLOP, side=0.2, mass=8.0),
        "viv": T("", "", body=ls.VIV),
        "light viv": T("", "", body=ls.VIV, mass=4.0, stiffness=235.42, damping=0.3747, diameter=0.08),
        "wing": T("", "", body=ls.WING, x_cg=0.1),
    }
    texts = {k: [vs.info(t), vs.strip_label(t), vs.speed_label(t)] for k, t in states.items()}
    scripts = {
        "belt": (
            T("", ""),
            [
                ("tap", 0.00002),
                ("run", 25.0),
                ("look", "stick-slip"),
                ("state", {"speed": 0.3}),
                ("run", 12.0),
                ("look", "faster"),
                ("state", {"theory": True}),
                ("look", "theory"),
                ("state", {"mass": 2.0, "speed": 0.1}),
                ("tap", 0.00002),
                ("run", 6.0),
                ("look", "heavier"),
            ],
        ),
        "gallop": (
            T("", "", body=ls.GALLOP, speed=3.0),
            [
                ("tap", 0.004),
                ("run", 8.0),
                ("look", "below onset"),
                ("state", {"speed": 6.0, "theory": True, "tab": vs.TAB_AMPLITUDE}),
                ("tap", 0.004),
                ("run", 160.0),
                ("look", "galloping"),
            ],
        ),
        "viv": (
            T("", "", body=ls.VIV, tab=vs.TAB_AMPLITUDE),
            [
                ("run", 30.0),
                ("look", "locked in"),
                ("state", {"speed": 0.45, "theory": True}),
                ("run", 30.0),
                ("look", "faster"),
            ],
        ),
        "wing": (
            T("", "", body=ls.WING, speed=18.0),
            [
                ("tap", 0.003),
                ("run", 4.0),
                ("look", "18 m/s"),
                ("state", {"speed": 25.0, "theory": True}),
                ("tap", 0.003),
                ("run", 15.0),
                ("look", "25 m/s"),
            ],
        ),
    }
    out = {"texts": texts} | {k: run(state, script) for k, (state, script) in scripts.items()}
    return {
        "about": "view_models/self_excited.py's panels on scripted runs, points landed as the page lands them",
        "cases": {k: {"inputs": {}, "outputs": v} for k, v in out.items()},
    }


def self_problems() -> dict:
    """Self-excited vibration's practice problems (`course/self_excited_trials.PROBLEMS`)."""
    from vib_tutorial.course.self_excited_trials import PROBLEMS
    from vib_tutorial.view_models.self_excited import SelfTrial

    cases = _problems(PROBLEMS, lambda setup: SelfTrial("", "", **setup), digits=9)
    return {"about": "Self-excited vibration's practice problems (course/self_excited_trials.PROBLEMS)", "cases": cases}


def _sorted_poles(lam) -> list:
    """Poles in the upper half plane (real ones included), by size, then by real part: [re, im]."""
    lam = np.asarray(lam)
    lam = lam[lam.imag >= 0]
    lam = lam[np.lexsort((lam.real, np.abs(lam)))]
    return _joint(lam)


def active_control() -> dict:
    """`core/active_control.py`: on the page's chain and a graded one, each loop (collocated, spilling over, lagging,
    fed back by position, with an absorber hung): its open matrices, the closed loop's poles, its oscillating poles
    and largest real part, a receptance; the root locus at four gains; the light-feedback estimate; each mode's damping
    tracked over the gain and the best gain; Den Hartog's absorber; the skyhook's transmissibilities."""
    from vib_tutorial.core import active_control as ac
    from vib_tutorial.core.model import ChainSystem

    systems = {
        "uniform": ChainSystem.uniform(4),
        "graded": ChainSystem(
            np.array([1.0, 2.0, 0.5, 1.2]), np.array([500.0, 300.0, 800.0, 400.0]), np.array([0.5, 8.0, 0.2, 1.0])
        ),
    }
    loops = {
        "collocated": (ac.Controller(), None),
        "spillover": (ac.Controller(sensor=0, actuator=3, gain=20.0), None),
        "lag": (ac.Controller(gain=100.0, lag=0.02), None),
        "position": (ac.Controller(gain=400.0, law=ac.POSITION), None),
        "absorber": (ac.Controller(gain=2.3), 0.05),
    }
    f = np.linspace(0.2, 8.0, 25)
    gains = np.concatenate([[0.0], np.geomspace(0.1, 1000.0, 30)])
    out = {}
    for sname, system in systems.items():
        cases = {}
        for lname, (ctrl, ratio) in loops.items():
            tmd = None if ratio is None else ac.tmd_for(system, ctrl.actuator, ratio)
            lp = ac.loop(system, ctrl, tmd)
            A, B, Cx = ac.closed_loop(system, ctrl, tmd)
            cases[lname] = {
                "controller": [ctrl.sensor, ctrl.actuator, ctrl.gain, ctrl.lag, ctrl.law],
                "ratio": ratio,
                "A": lp.A,
                "B": lp.B,
                "b": lp.b,
                "k": lp.k,
                "Cx": lp.Cx,
                "poles": _sorted_poles(np.linalg.eigvals(A)),
                "oscillating": [[p.freq_hz, p.zeta] for p in ac.oscillating_poles(A)],
                "max_real": ac.max_real(A),
                "frf": _joint(ac.frf(A, B, Cx, 0, 3, f)),
            }
        locus = {}
        for g in (0.0, 5.0, 50.0, 500.0):
            roots, _ = ac.root_locus(system, ac.Controller(), np.array([g]))
            locus[str(g)] = _sorted_poles(roots)
        out[sname] = {
            "system": [system.masses, system.stiffness, system.damping],
            "loops": cases,
            "locus": locus,
            "estimate": {
                "collocated": ac.modal_damping_estimate(system, ac.Controller()),
                "spillover": ac.modal_damping_estimate(system, ac.Controller(sensor=0, actuator=3)),
            },
            "tracked": {
                "collocated": ac.tracked_damping(system, ac.Controller(), gains),
                "spillover": ac.tracked_damping(system, ac.Controller(sensor=0, actuator=3), gains),
            },
            "best": [
                [*ac.best_gain(system, ac.Controller(sensor=s, actuator=3), mode)] for s in (3, 0) for mode in (0, 1)
            ],
            "tmd": [[*ac.tmd_for(system, mass, 0.05)] for mass in (3, 0)],
        }
    r = np.linspace(0.1, 4.0, 30)
    return plain({"f": f, "gains": gains, "systems": out, "skyhook": {"r": r, "curves": ac.skyhook(r, 0.1, 0.4)}})


def live_control() -> dict:
    """`view_models/live_control.py` scripted on the page's chain: a lagging loop's tap rung down, a stiff loop's, an
    unstable loop held to its limit, a hard tap pinned then let go, a sine dwell, a heavier mass, an absorber hung, the
    floor shaking, the loop off and a reset: the run's state after each, its record's tail, the damping landed, the
    dwell against the exact response, and the free body on the actuator's mass."""
    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.view_models import live_control as lc

    chain = ChainSystem.uniform(4)
    live = lc.LiveControl(chain, lc.Control(gain=20.0, lag=0.02))
    steps = []

    def check(action: str) -> None:
        rows = live.record.size
        point = lc.damping_point(live)
        fb = lc.free_body(live)
        ctrl = live.control.controller() if live.control.on else None
        response = {}
        for o in (3, 0):
            m = lc.response_measurement(live, o)
            response[str(o)] = (
                None
                if m is None
                else {
                    "measured": [m.freq_hz, m.response.real, m.response.imag, m.steady],
                    "exact": _joint(
                        lc.steady_response(live.system, ctrl, live.tmd, live.disturbance, o, np.array([m.freq_hz]))
                    ),
                }
            )
        steps.append(
            {
                "action": action,
                "t": live.t,
                "h": live.h,
                "changed_at": live.changed_at,
                "edits": list(live.edits),
                "z": live.z,
                "force": live.force,
                "saturated": live.saturated,
                "stable": live.stable(),
                "records": rows,
                "record_tail": live.record.y[max(0, rows - 3) : rows],
                "ready": lc.ring_ready(live),
                "point": None if point is None else [point.gain, list(point.freq_hz), list(point.zeta)],
                "response": response,
                "free_body": [[a.name, a.value] for a in fb.arrows] + [[fb.net.name, fb.net.value]],
            }
        )

    def ring(mass: int = 3) -> None:
        live.tap(mass)
        while not lc.ring_ready(live):
            live.advance(0.25)

    ring()
    check("lag rung")
    live.set_control(lc.Control(gain=200.0))
    ring()
    check("stiff rung")
    live.set_control(lc.Control(sensor=0, actuator=3, gain=20.0, limit=2.0))
    live.tap(3)
    live.advance(6.0)
    check("held to its limit")
    live.set_control(lc.Control(gain=20.0, limit=0.05))
    live.advance(4.0)
    live.tap(3)
    live.advance(0.5)
    check("pinned")
    while not lc.ring_ready(live):
        live.advance(0.25)
    check("let go")
    live.set_control(lc.Control(gain=5.0))
    live.set_disturbance(lc.Disturbance(kind=lc.SINE, mass=3, freq=1.5))
    live.advance(20.0)
    check("dwell")
    live.set_system(ChainSystem(np.array([1.0, 1.0, 2.0, 1.0]), chain.stiffness, chain.damping))
    live.advance(1.0)
    check("heavier")
    live.set_absorber(0.05)
    live.advance(2.0)
    check("absorber")
    live.set_disturbance(lc.Disturbance(kind=lc.FLOOR, freq=1.0))
    live.advance(10.0)
    check("floor")
    live.set_control(lc.Control(gain=5.0, lag=0.01, on=False))
    live.advance(1.0)
    check("off")
    live.reset()
    live.advance(0.5)
    check("reset")
    return plain({"steps": steps})


def control_views() -> dict:
    """`view_models/active_control.py`'s panels on scripted live runs (`script`, which the Rust replays): a state set
    (resolved on its chain and the run configured), a tap rung down and landed, a dwell run until its point lands, a
    run on; at each look the chain now and scrubbed back, the trace, the Damping, Root locus and Response tabs (their
    long curves digested), the readout, the sweep's frequencies and the resolved state. The scripts: the opening's
    loop tapped at three gains and then fed back by position; sensor and actuator apart, held to the limit; the
    absorber and the loop on the tip's receptance; the machine on its mount over the shaking floor."""
    from dataclasses import replace

    from vib_tutorial.core.model import ChainSystem
    from vib_tutorial.course import active_control_trials as tr
    from vib_tutorial.view_models import active_control as va
    from vib_tutorial.view_models import live_control as lc
    from vib_tutorial.view_models.recorder import Recorder

    def curve(c) -> dict:
        return {"x": c.x, "y": c.y}

    def run(system, start: dict, script: list) -> dict:
        state = va.resolve(replace(va.ControlState("", ""), **start).with_system(system), system)
        live = va.live(state, system)
        landed = va.Landed()
        recorder = Recorder()
        looks = []
        for op, arg in script:
            if op == "state":
                state = va.resolve(replace(state, **arg), system)
                va.configure(live, state)
            elif op == "ring":
                live.tap(arg)
                for _ in range(400):
                    if lc.ring_ready(live):
                        break
                    live.advance(0.1)
                point = lc.damping_point(live)
                assert point is not None, "a ring"
                landed.land(point)
            elif op == "dwell":
                for _ in range(1200):
                    live.advance(0.1)
                    m = lc.response_measurement(live, state.out)
                    if m is not None and recorder.land(m, va.response_key(live, state.out)) is not None:
                        break
            elif op == "run":
                live.advance(arg)
            elif op == "look":
                pic = va.chain_picture(live)
                back = va.chain_picture(live, arg["at"])
                tv = va.trace(live, state.out)
                dv = va.damping_view(live, landed)
                lv = va.locus_view(live, tuple(arg["trail"]), arg["whole"])
                rv = va.response_view(live, recorder, state.out)
                looks.append(
                    plain(
                        {
                            "t": live.t,
                            "state": state,
                            "picture": [
                                pic.x,
                                pic.force,
                                pic.force_scale,
                                pic.peak,
                                pic.actuator,
                                pic.sensor,
                                pic.floor,
                                pic.absorber,
                                pic.saturated,
                            ],
                            "back": [back.x, back.force, back.floor, back.absorber],
                            "trace": _digest(
                                plain(
                                    {
                                        "watched": curve(tv.watched),
                                        "sensor": curve(tv.sensor),
                                        "force": curve(tv.force),
                                        "rest": [tv.limit, list(tv.span), list(tv.marks), tv.top, tv.force_top],
                                    }
                                )
                            ),
                            "damping": _digest(
                                plain(
                                    {
                                        "now": curve(dv.now),
                                        "earlier": curve(dv.earlier),
                                        "exact": [curve(c) for c in dv.exact],
                                        "rest": [dv.gain, list(dv.x_range), list(dv.y_range), dv.unit, dv.note],
                                    }
                                )
                            ),
                            "locus": _digest(
                                plain(
                                    {
                                        "open": curve(lv.open),
                                        "now": curve(lv.now),
                                        "trail": curve(lv.trail),
                                        "path": _sorted_path(lv.path, lv.path_gains),
                                        "rest": [lv.whole, lv.stable, list(lv.x_range), list(lv.y_range), lv.note],
                                    }
                                )
                            ),
                            "response": _digest(
                                plain(
                                    {
                                        "now": curve(rv.now),
                                        "earlier": curve(rv.earlier),
                                        "exact": [[curve(c), name] for c, name in rv.exact],
                                        "rest": [rv.hz, list(rv.x_range), rv.label, rv.units, rv.note],
                                    }
                                )
                            ),
                            "readout": va.readout(live),
                            "info": va.info(live),
                            "sweep": list(va.sweep_frequencies(live)),
                        }
                    )
                )
        return {
            "system": plain([system.masses, system.stiffness, system.damping]),
            "start": plain(start),
            "script": script,
            "looks": looks,
        }

    look = {"at": 1.0, "trail": [], "whole": False}
    return {
        "runs": [
            run(
                tr.UNIFORM,
                {},
                [
                    ("look", look),
                    ("ring", 3),
                    ("look", {"at": 0.5, "trail": [20.0], "whole": True}),
                    ("state", {"gain": 5.0}),
                    ("ring", 3),
                    ("state", {"gain": 200.0}),
                    ("ring", 3),
                    ("look", {"at": 2.0, "trail": [20.0, 5.0, 200.0], "whole": True}),
                    ("state", {"law": "position", "gain": 400.0}),
                    ("ring", 3),
                    ("look", look),
                ],
            ),
            run(
                tr.UNIFORM,
                {"sensor": 0, "actuator": 3, "limit": 5.0, "tab": 1},
                [("ring", 3), ("run", 4.0), ("look", {"at": 3.0, "trail": [20.0], "whole": True})],
            ),
            run(
                tr.UNIFORM,
                {"gain": 2.3, "on": False, "absorber": True, "kind": "sine", "hz": 1.105, "tab": 2},
                [
                    ("dwell", None),
                    ("look", look),
                    ("state", {"hz": 1.5}),
                    ("dwell", None),
                    ("state", {"on": True, "absorber": False}),
                    ("dwell", None),
                    ("look", {"at": 30.0, "trail": [], "whole": False}),
                ],
            ),
            run(
                ChainSystem(np.array([1.0]), np.array([400.0]), np.array([4.0])),
                {"sensor": 0, "actuator": 0, "on": False, "kind": "floor", "hz": 15.915, "tab": 2},
                [("dwell", None), ("state", {"on": True}), ("run", 0.5), ("look", look)],
            ),
        ]
    }


def _sorted_path(path, gains) -> dict:
    """The locus as its points by gain, then size, then real part (the eigensolvers' orders differ)."""
    lam = path.x + 2j * np.pi * path.y  # the plane's y is Im λ/2π
    order = np.lexsort((lam.real, np.abs(lam), gains))
    return {"x": path.x[order], "y": path.y[order], "gains": np.asarray(gains)[order]}


def control_problems() -> dict:
    """Active control's practice problems (`course/active_control_trials.PROBLEMS`)."""
    from vib_tutorial.course.active_control_trials import PROBLEMS
    from vib_tutorial.view_models.active_control import ControlState

    cases = _problems(PROBLEMS, lambda setup: ControlState("", "", **setup), digits=9)
    return {"about": "Active control's practice problems (course/active_control_trials.PROBLEMS)", "cases": cases}


FIXTURES = {
    "sdof": sdof,
    "asymmetric_shaft": asymmetric_shaft,
    "rotor_model": rotor_model,
    "rotor_live": rotor_live,
    "rotor_faults": rotor_faults,
    "diagnostics": diagnostics,
    "identification": identification,
    "live_modal_test": live_modal_test,
    "modal_test_views": modal_test_views,
    "modal_test_problems": modal_test_problems,
    "live_machine": live_machine,
    "diagnostics_views": diagnostics_views,
    "diagnostics_problems": diagnostics_problems,
    "jeffcott_model": jeffcott_model,
    "jeffcott_live": jeffcott_live,
    "jeffcott_views": jeffcott_views,
    "jeffcott_problems": jeffcott_problems,
    "bearings_model": bearings_model,
    "bearings_live": bearings_live,
    "bearings_views": bearings_views,
    "bearings_problems": bearings_problems,
    "rotor_builder_model": rotor_builder_model,
    "builder_live": builder_live,
    "builder_views": builder_views,
    "builder_problems": builder_problems,
    "stability": stability,
    "text": text,
    "sdof_problems": sdof_problems,
    "stability_problems": stability_problems,
    "pendulum": pendulum,
    "pendulum_views": pendulum_views,
    "pendulum_problems": pendulum_problems,
    "isolation": isolation,
    "isolation_views": isolation_views,
    "isolation_problems": isolation_problems,
    "forcing": forcing,
    "forcing_views": forcing_views,
    "forcing_problems": forcing_problems,
    "deriving": deriving,
    "deriving_views": deriving_views,
    "deriving_problems": deriving_problems,
    "bases": bases,
    "bases_views": bases_views,
    "bases_problems": bases_problems,
    "state_modes": state_modes,
    "state_space_views": state_space_views,
    "state_space_problems": state_space_problems,
    "rigid_body": rigid_body,
    "rigid_body_views": rigid_body_views,
    "rigid_body_problems": rigid_body_problems,
    "equations_snapshot": equations_snapshot,
    "modal": modal,
    "sim_views": sim_views,
    "sim_problems": sim_problems,
    "frf_matrix": frf_matrix,
    "frf_views": frf_views,
    "frf_problems": frf_problems,
    "rigid_mounts": rigid_mounts,
    "mounts_views": mounts_views,
    "mounts_problems": mounts_problems,
    "modal_coupling": modal_coupling,
    "substructure": substructure,
    "coupling_views": coupling_views,
    "coupling_problems": coupling_problems,
    "cms_views": cms_views,
    "cms_problems": cms_problems,
    "integration": integration,
    "integration_views": integration_views,
    "integration_problems": integration_problems,
    "continuum": continuum,
    "continuum_bodies": continuum_bodies,
    "live_continuum": live_continuum,
    "continuum_views": continuum_views,
    "continuum_problems": continuum_problems,
    "frame": frame,
    "live_frame": live_frame,
    "frame_views": frame_views,
    "frame_problems": frame_problems,
    "signals": signals,
    "live_signals": live_signals,
    "signals_views": signals_views,
    "signals_problems": signals_problems,
    "noise": noise,
    "random_vibration": random_vibration,
    "live_random": live_random,
    "random_views": random_views,
    "random_problems": random_problems,
    "gyroscope": gyroscope,
    "sliding_top": sliding_top,
    "live_top": live_top,
    "gyroscope_views": gyroscope_views,
    "gyroscope_problems": gyroscope_problems,
    "torsional": torsional,
    "live_train": live_train,
    "torsional_views": torsional_views,
    "torsional_problems": torsional_problems,
    "oma": oma,
    "live_oma": live_oma,
    "oma_views": oma_views,
    "oma_problems": oma_problems,
    "rotor_measurements_model": rotor_measurements_model,
    "rotor_fits": rotor_fits,
    "rotor_swept_fit": rotor_swept_fit,
    "rotor_measurements_live": rotor_measurements_live,
    "rotor_measurements_problems": rotor_measurements_problems,
    "rotor_measurements_views": rotor_measurements_views,
    "rotor_measurements_fit_views": rotor_measurements_fit_views,
    "model_updating": model_updating,
    "live_updating": live_updating,
    "updating_problems": updating_problems,
    "updating_views": updating_views,
    "test_planning": test_planning,
    "live_planning": live_planning,
    "variability": variability,
    "live_ring": live_ring,
    "shock": shock,
    "seismic": seismic,
    "live_shock": live_shock,
    "shock_views": shock_views,
    "shock_problems": shock_problems,
    "variability_views": variability_views,
    "variability_problems": variability_problems,
    "planning_views": planning_views,
    "planning_problems": planning_problems,
    "quarter_car": quarter_car,
    "live_car": live_car,
    "quarter_car_views": quarter_car_views,
    "quarter_car_problems": quarter_car_problems,
    "fatigue": fatigue,
    "live_fatigue": live_fatigue,
    "fatigue_views": fatigue_views,
    "fatigue_problems": fatigue_problems,
    "radiation": radiation,
    "live_acoustics": live_acoustics,
    "acoustics_views": acoustics_views,
    "acoustics_problems": acoustics_problems,
    "duffing": duffing,
    "live_duffing": live_duffing,
    "duffing_views": duffing_views,
    "duffing_problems": duffing_problems,
    "fluid": fluid,
    "live_fluid": live_fluid,
    "fluid_views": fluid_views,
    "fluid_problems": fluid_problems,
    "self_excited": self_excited,
    "live_self": live_self,
    "self_views": self_views,
    "self_problems": self_problems,
    "active_control": active_control,
    "live_control": live_control,
    "control_views": control_views,
    "control_problems": control_problems,
}


# ------------------------------------------------------------------ comparing


def _numbers(data: Any) -> np.ndarray | None:
    """`data` as a float array if it's a (nested) list of numbers or spelled non-finites, else None."""
    if isinstance(data, bool) or not isinstance(data, (int, float, str, list)):
        return None
    if isinstance(data, str):
        return np.array(float(data)) if data in ("nan", "inf", "-inf") else None
    try:
        a = np.array(data, dtype=float)
    except (TypeError, ValueError):
        return None
    return a if a.dtype.kind == "f" else None


def _shapes(found: Any, want: Any, freq: list, path: str) -> list[str]:
    a = np.asarray(found["re"]) + 1j * np.asarray(found["im"])
    b = np.asarray(want["re"]) + 1j * np.asarray(want["im"])
    if a.shape != b.shape:
        return [f"{path}: shape {a.shape} against {b.shape}"]
    f = np.asarray(freq, dtype=float)
    out = []
    for i in range(len(f)):
        if np.sum(np.isclose(f, f[i], rtol=1e-6)) > 1:
            continue  # a repeated frequency: any basis of its modes is as right
        mac = abs(np.vdot(a[i], b[i])) ** 2 / (np.vdot(a[i], a[i]).real * np.vdot(b[i], b[i]).real)
        if mac < MAC_MIN:
            out.append(f"{path}[{i}]: MAC {mac:.9f} with the fixture's")
    return out


def compare(
    found: Any, want: Any, path: str = "", floors: dict[str, float] | None = None, key: str = "", rtol: float = RTOL
) -> list[str]:
    """Where `found` (a fixture as built now) differs from `want` (as kept), beyond the tolerances (module): RTOL of
    an array's largest number (`rtol`: `LOOSE`'s for an iterative fit's), or a field's floor (`FLOORS`, by the key
    it's under) where larger."""
    floors = floors or {}
    a, b = _numbers(found), _numbers(want)
    if a is not None and b is not None:
        if a.shape != b.shape:
            return [f"{path}: shape {a.shape} against {b.shape}"]
        both = np.isfinite(b)
        if not np.array_equal(np.isfinite(a), both) or not np.array_equal(np.isnan(a), np.isnan(b)):
            return [f"{path}: not finite in different places"]
        if not np.array_equal(a[~both], b[~both], equal_nan=True):
            return [f"{path}: infinities of different signs"]
        scale = float(np.abs(b[both]).max()) if both.any() else 0.0
        worst = float(np.abs(a[both] - b[both]).max()) if both.any() else 0.0
        allowed = max(rtol * scale, floors.get(key, 0.0))
        return [] if worst <= allowed else [f"{path}: off by {worst:.3g} (of {scale:.3g})"]
    if isinstance(want, dict) and isinstance(found, dict):
        if found.keys() != want.keys():
            return [f"{path}: keys {sorted(found)} against {sorted(want)}"]
        out = []
        for k in want:
            if k in ARBITRARY:
                continue
            if k == "shapes" and "freq_hz" in want and "whirl" in want:
                out += _shapes(found[k], want[k], want["freq_hz"], f"{path}.{k}")
            else:
                out += compare(found[k], want[k], f"{path}.{k}", floors, k, rtol)
        return out
    if isinstance(want, list) and isinstance(found, list):
        if len(found) != len(want):
            return [f"{path}: {len(found)} items against {len(want)}"]
        pairs = enumerate(zip(found, want, strict=True))
        return [p for i, (x, y) in pairs for p in compare(x, y, f"{path}[{i}]", floors, key, rtol)]
    return [] if found == want else [f"{path}: {found!r} against {want!r}"[:300]]
