"""Rotor stability's session (#689 item 10): what the page does with its run, with no Qt, so another front end (the
Rust/WASM spike's, the asymmetric shaft its heavy case) runs the same session the widget does.

The widget (`gui/stability.py`) binds its controls to a `StabilityTrial` and calls these; it draws what they return.
The session holds the rotor (`system`, as changed), the setup it came from (`loaded`: its fields no box shows) and the
live run (`live_rotor.LiveRotor`, its waterfall fed and its trip set at `stability_trials.TRIP`), and keeps to these
rules:

- **A setup** (`load(trial)`): the rotor as it says, from rest, heading for its speed. It returns the state the
  controls show (the speed filled in where the trial leaves it to the preset).
- **A preset changed** (`preset(state)`): a fresh rotor of that preset, from rest, with the settings that aren't the
  rotor's kept (the tab, the theory and the waterfall's scale, the playback). It returns the state the controls show.
- **A box changed** (`edit(element, which, value)`) and **the speed** (`set_speed`): live changes; the run carries on.
  The first change since the setup is kept (`handled_at`), as the time the reader played.
- **The whole-step rule** (`advance`): a slice under half the simulator's step rounds to none, so then it takes one
  whole step (else a test's `step` would ask for the same remainder for ever); a tripped run takes none.
- **The restart** (`restart(state)`): from rest again, the points kept (each tap's decay, each sweep); Start after a
  trip restarts (`resume`).
- **The text**: the clock while scrubbing (`clock`), the frame stats' context (`context`), and the note shown in
  place of boxes when the part picked has none (`boxes_note`).

Working on it: `tests/test_sessions.py` runs a scripted session (a preset, a box changed, a tap, the trip and the
restart) with no Qt; `tests/test_stability_page.py` checks the page through its widgets.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

from ..core.rotor import RotorSystem
from ..course.stability_trials import TRIALS, TRIP, StabilityTrial
from . import jeffcott as body_view
from . import stability as view
from .live_rotor import LiveRotor
from .text import number as sig

KEPT_BY_A_PRESET = ("tab", "theory", "log", "playback")  # a new preset keeps these; the rest is the preset's
NO_BOXES = (
    "Plain journal bearings: their oil film's stiffness and damping come from the speed and the load, "
    "not from boxes (the Bearings page, later, opens them up)."
)


class StabilitySession:
    """Rotor stability's rotor and run (see the module)."""

    def __init__(self, first: StabilityTrial | None = None) -> None:
        first = first or TRIALS[0]
        self.loaded: StabilityTrial = first  # the setup the rotor came from (its fields the boxes don't show)
        self.system: RotorSystem = first.system()
        self.live = LiveRotor(self.system, 0.0)
        self.live.trip = TRIP
        self.live.watch_spectra()
        self.handled_at: float | None = None

    # ------------------------------------------------------------- setups
    def load(self, trial: StabilityTrial) -> StabilityTrial:
        """A setup (see the module): the state the controls show."""
        self.loaded = trial
        self.system = trial.system()
        self.handled_at = None
        shown = dataclasses.replace(trial, target_rpm=trial.running_rpm())
        self.start(shown)
        return shown

    def preset(self, state: StabilityTrial) -> StabilityTrial:
        """A new preset (see the module): the state the controls show."""
        self.handled()
        fresh = StabilityTrial(preset=state.preset)
        self.loaded = dataclasses.replace(fresh, **{f: getattr(state, f) for f in KEPT_BY_A_PRESET})
        self.system = fresh.system()
        shown = dataclasses.replace(self.loaded, target_rpm=fresh.running_rpm())
        self.start(shown)
        return shown

    def state(self, read: StabilityTrial) -> StabilityTrial:
        """The page's state: `read`, the controls' settings over the loaded setup, with the rotor as changed (None
        while it is still the setup's own)."""
        return dataclasses.replace(read, rotor=None if self.system == read.system() else self.system)

    def blank(self) -> StabilityTrial:
        """The loaded setup without what isn't a setting (its name, note and prediction, the rotor), for the
        controls to be read over."""
        return dataclasses.replace(self.loaded, name="", note="", predict=None, rotor=None)

    # ------------------------------------------------------------- live changes
    def handled(self) -> None:
        if self.handled_at is None:
            self.handled_at = self.live.t

    def set_speed(self, state: StabilityTrial) -> None:
        self.handled()
        self.live.set_speed(state.running_rpm())

    def edit(self, element: int, which: int, value: float) -> bool:
        """Box `which` of part `element` set to `value`: a live change. True if the rotor changed."""
        self.handled()
        return self.set_system(view.edited(self.system, element, which, value))

    def set_system(self, system: RotorSystem) -> bool:
        if system == self.system:
            return False
        self.system = system
        self.live.set_system(system)
        return True

    def push(self, dx: float, dy: float) -> None:
        """The reader's push on the disk, dragged (dx, dy) on the view."""
        self.handled()
        self.live.hand(body_view.hand_force(self.system, complex(dx, dy)))

    def let_go(self) -> None:
        self.live.hand(0j)

    def tap(self) -> None:
        self.handled()
        self.live.tap()

    # ------------------------------------------------------------- the run
    def start(self, state: StabilityTrial) -> None:
        """From rest, heading for the state's speed at its ramp."""
        self.live.set_ramp(state.ramp)
        self.live.start(self.system, 0.0)
        self.live.set_speed(state.running_rpm())

    def restart(self, state: StabilityTrial) -> None:
        """From rest again, the taps' decays and the sweeps kept."""
        sweeps, decays = list(self.live.sweeps), list(self.live.decays)
        self.start(state)
        self.live.sweeps[:0] = sweeps
        self.live.decays[:0] = decays

    def resume(self, state: StabilityTrial) -> bool:
        """Start pressed: a tripped run restarts (True)."""
        if not self.live.tripped:
            return False
        self.restart(state)
        return True

    def advance(self, duration: float) -> None:
        """On by `duration` s, by the whole-step rule (see the module)."""
        if not self.live.advance(duration) and not self.live.tripped:
            self.live.advance(self.live.sim.step_size())

    # ------------------------------------------------------------- the text
    def clock(self, t: float) -> str:
        return f"t = {sig(t, 4)} s (paused at {sig(self.live.t, 4)} s)"

    def context(self, preset_name: str) -> str:
        return f"{preset_name}, {sig(self.live.rpm, 4)} rpm"


def boxes_note(specs: Sequence[object]) -> str:
    """The note in place of the part's boxes: none when it has some."""
    return "" if specs else NO_BOXES
