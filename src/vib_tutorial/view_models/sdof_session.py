"""The Single oscillator's session (#689 item 10): what the page does with its run, its recorder and its sweep, with
no Qt, so another front end (the Rust/WASM spike's) runs the same session the widget does.

The widget (`gui/sdof.py`) binds its controls to an `SdofTrial` and calls these; it draws what they return. The
session holds the live mass and its viscous ghost (`live_mass.LiveMass`, stepped side by side), the recorder's points
(`recorder.Recorder`) and a sweep running (`recorder.Sweep`), and keeps to these rules:

- **A setup** (`setup(state)`, a trial or Defaults): the oscillator and drive as the state says, from rest, the
  points cleared and any sweep stopped; then plucked from `x0_mm` and swept if it says. It returns whether the run
  should go (plucked, driven or swept).
- **A change** (`push(state)`): the mass and the ghost take m, k, c, the law and the drive as they run (a live change,
  `Simulator.set_system`'s rules); the first since the setup is kept (`handled_at`), as the time the reader played.
- **A pluck**: `grab()` holds both masses where the mass is, `pull(x)` moves them, `let_go()` lets them run.
- **The recorder's measuring rule** (`measure(key)`): every `MEASURE_EVERY` s of driven run (never while held), the
  last 2.5 × `recorder.PERIODS` periods since the last change are fitted at the drive; a steady swing lands a point
  for the system `key`. A sweep then moves on to its next frequency, or ends after its last.
- **The ghost** runs whatever the law (it's cheap), so it's in step when it shows (`view.ghosted`).
- **The scrub** (`scrub(t, …)`): paused, the mass, its ghost and the forces at an earlier time `t`, read off the
  record, and the body's scale fitted to the swing in the `PEAK_SECONDS` before `t`.

Working on it: `tests/test_sessions.py` runs a scripted session (a pluck, a change, a sweep landing points, a
scrub) with no Qt; `tests/test_sdof_page.py` checks the page through its widgets.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import recorder as rec
from . import sdof as view
from .live_mass import COL, LiveMass
from .sdof import SdofTrial
from .text import number as sig

PEAK_SECONDS = 3.0  # the body's scale fits the largest swing this recent
MEASURE_EVERY = 0.2  # s of run between the recorder's looks


@dataclass(frozen=True)
class Measured:
    """What one look by the recorder did: a point landed, and the sweep's next frequency (None: no sweep running,
    or it has just ended, `ended`)."""

    landed: bool
    next_hz: float | None = None
    ended: bool = False


@dataclass(frozen=True)
class ScrubView:
    """The run at an earlier time, paused: the mass's x, v and force, the ghost's x (None: not shown), the swing the
    body's scale fits, and the clock's text."""

    t: float
    x: float
    v: float
    f: float
    ghost: float | None
    swing: float
    clock: str


class SdofSession:
    """The Single oscillator's run, recorder and sweep (see the module)."""

    def __init__(self) -> None:
        self.live = LiveMass()
        self.ghost = LiveMass()  # the viscous mass, beside it under another law
        self.recorder = rec.Recorder()
        self.sweep: rec.Sweep | None = None
        self.handled_at: float | None = None  # the run's time at the reader's first change since the last setup
        self.measured_at = -1.0

    # ------------------------------------------------------------- setups and changes
    def setup(self, state: SdofTrial) -> bool:
        """A setup (see the module): True if the run should go."""
        self.recorder.clear()
        self.sweep = None
        self.push(state)
        self.reset()
        self.handled_at = None
        if state.x0_mm:
            for live in (self.live, self.ghost):
                live.hold(1e-3 * state.x0_mm)
                live.let_go()
        return bool(state.x0_mm or state.drive or state.sweep)

    def push(self, state: SdofTrial) -> None:
        """The mass and the ghost to `state`: a live change, the drive with it (the hysteretic stand-in's c follows
        the drive's frequency)."""
        self.ghost.set_params(view.viscous(state))
        d = view.drive(state)
        for live in (self.live, self.ghost):
            live.set_drive(d)
        self.live.set_params(view.params(state))

    def handled(self) -> None:
        """The reader changed something: the first time since the setup is kept."""
        if self.handled_at is None:
            self.handled_at = self.live.t

    # ------------------------------------------------------------- a pluck
    def grab(self) -> float:
        """Both masses held where the mass is: its x."""
        self.handled()
        x = self.live.x
        for live in (self.live, self.ghost):
            live.hold(x)
        return x

    def pull(self, x: float) -> None:
        for live in (self.live, self.ghost):
            live.hold(x)

    def let_go(self) -> None:
        for live in (self.live, self.ghost):
            live.let_go()

    @property
    def held(self) -> bool:
        return self.live.held is not None

    # ------------------------------------------------------------- the run
    def reset(self) -> None:
        """Back to rest at t = 0; the points kept, a sweep back to its first frequency."""
        for live in (self.live, self.ghost):
            live.reset()
        self.measured_at = -1.0
        if self.sweep is not None:
            self.sweep = rec.Sweep(self.sweep.freqs)

    def advance(self, duration: float) -> None:
        """The mass on by `duration`, and the ghost to its time."""
        self.live.advance(duration)
        self.ghost.advance(self.live.t - self.ghost.t)

    # ------------------------------------------------------------- the recorder and the sweep
    def measure(self, key: tuple) -> Measured | None:
        """The recorder's look, if one is due (see the module): None if it isn't, or nothing landed."""
        live = self.live
        if not live.drive.on or live.held is not None or live.t - self.measured_at < MEASURE_EVERY:
            return None
        self.measured_at = live.t
        t, y = live.record.window(2.5 * rec.PERIODS / live.drive.freq_hz)
        m = rec.measure(t, y[:, COL["x"]], y[:, COL["f"]], live.drive.freq_hz, since=live.changed_at)
        if m is None or self.recorder.land(m, key) is None:
            return None
        if self.sweep is None:
            return Measured(True)
        if self.sweep.landed() is None:
            self.sweep = None
            return Measured(True, ended=True)
        return Measured(True, self.sweep.frequency)

    def start_sweep(self, state: SdofTrial) -> float | None:
        """A sweep over the state's range about f<sub>n</sub>: its first frequency."""
        o = view.oscillator(state)
        freqs = rec.sweep_frequencies(o.natural_hz, o.zeta, state.sweep_points, state.sweep_from, state.sweep_to)
        self.sweep = rec.Sweep(freqs)
        return self.sweep.frequency

    def stop_sweep(self) -> None:
        self.sweep = None

    # ------------------------------------------------------------- the scrub
    def scrub(self, t: float, ghosted: bool) -> ScrubView:
        """The run at time `t`, read off the record (see the module)."""
        r = self.live.record
        ts = r.t[: r.size]
        x, v, f = (float(np.interp(t, ts, r.y[: r.size, COL[c]])) for c in ("x", "v", "f"))
        g = self.ghost.record
        ghost = float(np.interp(t, g.t[: g.size], g.y[: g.size, COL["x"]])) if ghosted and g.size else None
        recent = r.y[: r.size, COL["x"]][(ts >= t - PEAK_SECONDS) & (ts <= t)]  # the swing then, not at the pause
        swing = max(float(np.abs(recent).max()) if recent.size else 0.0, abs(x))
        clock = f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)"
        return ScrubView(t, x, v, f, ghost, swing, clock)
