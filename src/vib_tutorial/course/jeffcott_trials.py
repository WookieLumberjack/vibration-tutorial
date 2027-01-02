"""The Jeffcott rotor page's Things to try and practice problems (#478 Phase 5): its state (Defaults, trials and
problems share it), the eight trials, and the problems that stay with it when the page splits (the rest go to
Rotor stability, next).

The state is a `rotor_practice.RotorSetup` (a preset and what's changed on it, as the problems set it) with the
page's own fields: the unbalance and skew where a trial hides them, the part picked, the station and probe read,
the tab, the theory, the polar plot, the playback, the balancing planes and the ramp rate. `tests/
test_live_rotor.py` checks the trials' numbers, `tests/test_practice.py` the problems; `NOTES_HTML`, the Theory
(`theory/jeffcott.html`), gathered without Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from ..core.practice import Prediction
from ..core.rotor import RotorSystem
from ..core.rotor_presets import RotorPreset, rotor_presets
from . import rotor_figures
from .links import load_notes
from .rotor_practice import CLASSIC, STAYS, RotorSetup
from .rotor_practice import PROBLEMS as ROTOR_PROBLEMS
from .trials_text import trials_html

TAB_RESPONSE, TAB_CAMPBELL, TAB_BALANCING = range(3)
PLAYBACK = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
REAL_TIME = PLAYBACK.index(1.0)
OFF_CENTER, OVERHUNG, ANISOTROPIC, LONG = (
    "Off-center disk",
    "Overhung rotor",
    "Anisotropic supports",
    "Long shaft, with its mass",
)
PRESETS = (CLASSIC, OFF_CENTER, ANISOTROPIC, OVERHUNG, LONG)  # the rotors the page offers
TWO_PLANES = (0.1, 0.9)  # the two-plane trial's planes, as shares of the span


# The page's choices and tips (the egui port's export reads them).
STATION_NAMES = ("Bearing A", "Disk", "Midspan", "Bearing B")
PROBES = ("x", "y")
PROBE_NAMES = ("x, sideways", "y, up and down")
PLANE_NAMES = ("One plane, the disk", "Two planes, near the bearings")

TIPS = {
    "preset": "<p>A rotor: the classic Jeffcott rotor, a disk at the middle of a slender shaft; the disk off "
    "center, where it tilts as it whirls; supports stiffer one way than the other; a large disk overhung past a "
    "bearing; a long shaft as heavy as its disk. Changing it starts again, held until Start.</p>",
    "speed": "<p>The speed the rotor heads for, at 200 rpm a second. Change it as it runs to run up, dwell or "
    "coast down.</p>",
    "element": "<p>The part to change: the disk, the shaft or a bearing. Or press it in the drawing.</p>",
    "tap": "<p>Hit the disk sharply, a little off center: it rings at its whirl frequencies, forward and "
    "backward, its tilting ones too. Held at one speed for a second, the ring lands its frequencies on the "
    "Campbell tab.</p>",
    "station": "<p>Where the probe reads the shaft: at a bearing, the disk or midspan.</p>",
    "probe": "<p>Which way the probe reads: sideways (x) or up and down (y). A probe reads the 1X's projection on "
    "its axis; on round supports the two read the same size, 90° apart.</p>",
    "theory": "<p>Draw what the model predicts: on the Response tab the steady 1X response and the critical "
    "speeds; on the Campbell tab the whirl modes' frequencies against speed (forward solid, backward dashed) and "
    "where the 1X line meets them.</p>",
    "polar": "<p>Show the 1X as a polar plot: each revolution's vector, its length the amplitude and its angle "
    "the phase, a loop through each critical.</p>",
    "clear": "<p>Forget the measured points.</p>",
    "planes": "<p>Balance in one plane (the disk's, read at the disk), or in two planes near the bearings, read "
    "at both bearings: a skewed disk's couple needs two.</p>",
    "weight": "<p>The trial weight: its mass times its radius (g·mm), and where it goes, in degrees from the "
    "keyphasor mark the way the shaft turns.</p>",
    "read": "<p>Read the probes now: the 1X averaged over the last 10 revolutions, at a steady speed.</p>",
    "stick": "<p>Stick the trial weight on in the plane picked, as it runs: any trial weight in another plane "
    "comes off.</p>",
    "correct": "<p>Take the trial weights off and put the correction the readings call for on.</p>",
    "again": "<p>Forget the readings and take every weight back off, to the rotor as found.</p>",
}
BODE_TIP = (
    "<p>The 1X at the picked station and probe against speed, a revolution a point as it runs: its amplitude, and "
    "its phase, the angle the vibration peaks at measured from the keyphasor mark (a lag is negative). Points on "
    "a rotor since changed are paler. <i>Show the theory</i> adds the steady response and the critical speeds.</p>"
)
POLAR_TIP = (
    "<p>The 1X as a vector each revolution: amplitude out from the center, phase round it. A run through a "
    "critical draws a loop, its widest point at the critical.</p>"
)
CAMPBELL_TIP = (
    "<p>The Campbell diagram, built by hand: tap the disk at a steady speed and, a second later, what it rang at "
    "lands here, forward whirls filled and backward ones hollow, larger the stronger. The dashed line is 1X, where "
    "the unbalance drives it; the vertical line the speed now. <i>Show the theory</i> adds the whirl modes' "
    "branches and where 1X meets them: the critical speeds.</p>"
)
STRIP_TIP = (
    "<p>The disk's whirl as a probe reads it, sideways (x) and up and down (y), each change marked. The two are "
    "90° apart on round supports: the disk circles.</p>"
)
FORCES_TIP = (
    "<p>The disk cut free, seen end on, the shaft turning counterclockwise: the unbalance's pull, out through the "
    "heavy spot (the dot), the shaft's spring, pulling the disk back toward the bearings' axis (the small circle), "
    "any damping and your push. They add up to m a. Through a critical the shaft's pull swings round from behind "
    "the heavy spot to opposite it.</p>"
)


TRIALS_TIP = (
    "<p>Setups to come back to, each showing one idea from the notes. Once you've handled the rotor, some ask "
    "you to predict what you'll see first.</p>"
)
RESET_TIP = "<p>Start the rotor again from rest, held until started; your points are kept.</p>"


def _preset(name: str) -> RotorPreset:
    return next(p for p in rotor_presets() if p.name == name)


@dataclass(frozen=True)
class JeffcottTrial(RotorSetup):
    """The page's state, and a trial: a rotor (a preset, what's changed on it), the speed it heads for
    (`target_rpm`, None: the preset's), its unbalance and skew where a trial sets them (g·mm and degrees from the
    mark; None: the preset's), the part picked (`jeffcott.ELEMENTS`), the station and probe the Response tab
    reads, the tab, the theory and polar plot shown, the playback, the balancing planes (one: the disk's; two:
    planes along the shaft, read at the bearings) and the rate it changes speed at."""

    name: str = ""
    note: str = ""
    unbalance: float | None = None  # g·mm
    unbalance_angle: float | None = None  # degrees from the mark
    skew: float | None = None  # degrees, the disk's tilt on the shaft
    element: int = 0
    station: int = 1  # the disk
    direction: str = "x"
    tab: int = TAB_RESPONSE
    theory: bool = False
    polar: bool = False
    playback: int = REAL_TIME
    planes: int = 1
    ramp: float = 200.0  # rpm/s
    predict: Prediction | None = None  # asked once the reader has played

    def system(self) -> RotorSystem:
        s = super().system()
        if self.rotor is not None:  # the whole rotor, as it was changed
            return s
        changes: dict[str, float] = {}
        if self.unbalance is not None:
            changes["unbalance"] = self.unbalance * 1e-6
        if self.unbalance_angle is not None:
            changes["unbalance_angle"] = math.radians(self.unbalance_angle)
        if self.skew is not None:
            changes["skew"] = math.radians(self.skew)
        return s.with_(**changes) if changes else s

    def running_rpm(self) -> float:
        return self.target_rpm if self.target_rpm is not None else self.base.target_rpm

    def top(self) -> float:
        """The speeds the plots show."""
        return self.top_rpm if self.top_rpm is not None else max(self.base.top_rpm / 2, 1.25 * self.running_rpm())


PRACTICE_SETUP = JeffcottTrial

TRIALS = (
    JeffcottTrial(
        name="Through the critical",
        note="The disk at midspan runs up to 3000 rpm at 200 rpm a second, and the Response tab plots the disk's "
        "1X a revolution a point. It peaks just past the critical speed, 1584 rpm, at about 0.22 mm, and its phase swings "
        "from in step with the heavy spot, through 90° behind it at the critical, to nearly opposite it above. "
        "Watch the free-body diagram as it passes: the shaft's pull swings round with it.",
        target_rpm=3000.0,
        predict=Prediction(
            "Now well above the critical, at 3000 rpm. Where is the disk's high spot, the way it is pushed out?",
            ("Nearly opposite the heavy spot", "At the heavy spot", "90° behind it"),
            0,
            why=(
                "",
                "That's below the critical, where the shaft's spring outweighs the disk's inertia.",
                "90° is the critical itself, where only the damping holds it.",
            ),
        ),
    ),
    JeffcottTrial(
        name="It centers itself",
        note="Held at 4800 rpm, three times the critical, the disk whirls about 23 µm: just over <m>e</m>, how far its "
        "center of mass sits off the shaft's axis (20 g·mm on 1 kg is 20 µm). It spins about its own center of "
        "mass, the heavy spot on the inside of its orbit. Push the disk by hand and let go: it rings at 1584 rpm's "
        "26.4 Hz and settles back.",
        target_rpm=4800.0,
        predict=Prediction(
            'Held at 4800 rpm, three times the critical, with 20 g·mm of unbalance on the 1 kg disk (its center of mass e = 20 µm off the axis). How far does the disk whirl?',
            (
                "Far more than 20 µm: it's unbalanced",
                'About 20 µm, a little over',
                'Hardly at all',
            ),
            1,
            why=(
                'Well above the critical the disk spins about its own center of mass: it whirls about e, a little over 20 µm.',
                '',
                'The disk spins about its center of mass, which sits 20 µm off the axis: it whirls about that far, the heavy spot inside its orbit.',
            ),
        ),
    ),
    JeffcottTrial(
        name="Tap it at speed",
        preset=OFF_CENTER,
        note="The disk at <m>a</m>/<m>L</m> = 0.3 tilts as it whirls. Tap it at rest, then at 3000 and 6000 rpm, each time held "
        "a second: the Campbell tab lands what it rings at. <then>The first mode hardly moves, but the disk's tilting "
        "mode splits: 360 Hz at rest, 289 Hz backward and 465 Hz forward at 6000 rpm. <i>Show the theory</i> "
        "draws the branches.",
        target_rpm=3000.0,
        top_rpm=8000.0,
        tab=TAB_CAMPBELL,
    ),
    JeffcottTrial(
        name="An overhung disk",
        preset=OVERHUNG,
        note="A large disk 100 mm past bearing B tilts as much as it moves, and its first mode, 870 rpm at rest, "
        "splits with the speed. Running up to 2000 rpm, the unbalance finds only the forward branch, at 1284 "
        "rpm; the backward one, met at 664 rpm, it passes by.",
        target_rpm=2000.0,
        predict=_preset(OVERHUNG).predict,
    ),
    JeffcottTrial(
        name="Supports stiffer one way",
        preset=ANISOTROPIC,
        note="The supports are four times stiffer up and down than sideways. Running up to 2500 rpm, the probe "
        "in x peaks at 1365 rpm and the one in y (pick it) at 1668 rpm; between them the disk whirls backward, "
        "against the spin, on a flat ellipse.",
        target_rpm=2500.0,
        predict=_preset(ANISOTROPIC).predict,
    ),
    JeffcottTrial(
        name="A shaft with its own mass",
        preset=LONG,
        note="A 2 kg disk on a 1 m shaft that weighs more than it does. Running up to 8000 rpm, <then>it passes two "
        "criticals, 1589 and 6582 rpm: the second is the shaft's own bending, which a massless shaft (the "
        "Jeffcott model) would miss.",
        target_rpm=8000.0,
        top_rpm=8000.0,
    ),
    JeffcottTrial(
        name="Balance it by hand",
        note="The heavy spot is hidden. At a steady 1200 rpm, read it as found (Balancing tab), stick a trial "
        "weight on the disk and read it again: the two readings give the influence coefficient, and the weight "
        "that cancels the unbalance. Put that on and read it a third time.",
        unbalance=35.0,
        unbalance_angle=130.0,
        target_rpm=1200.0,
        tab=TAB_BALANCING,
    ),
    JeffcottTrial(
        name="Two planes",
        preset=OFF_CENTER,
        note="The disk is skewed on its shaft as well as unbalanced: a couple, which one weight on the disk can't "
        "cancel at both bearings. Read the probes at the bearings, try a weight in each plane in turn, and the "
        "three readings give the two weights that cancel both.",
        unbalance=20.0,
        unbalance_angle=60.0,
        skew=0.05,
        target_rpm=1200.0,
        tab=TAB_BALANCING,
        planes=2,
    ),
)

PROBLEMS = tuple(p for p in ROTOR_PROBLEMS if p.key in STAYS)

NOTES_HTML = load_notes("jeffcott", figures=rotor_figures.FIGURES, problems=PROBLEMS, trials=trials_html(TRIALS))

__all__ = ["CLASSIC", "NOTES_HTML", "PRACTICE_SETUP", "PROBLEMS", "STAYS", "TRIALS", "JeffcottTrial"]
