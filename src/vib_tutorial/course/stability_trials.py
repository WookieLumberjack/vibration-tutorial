"""The Rotor stability page's Things to try and practice problems (#478 Phase 5): its state (Defaults, trials and
problems share it), the seven trials, and the problems it takes over from the old rotor page.

The state is a `rotor_practice.RotorSetup` (a preset and what's changed on it, as the problems set it) with the
page's own fields: the seal at the disk and the bearings' swirl where a trial sets them, the part picked, the tab,
the theory, the playback and the ramp rate. `tests/test_live_stability.py` checks the trials' numbers,
`tests/test_practice.py` the problems; `NOTES_HTML`, the Theory (`theory/stability.html`), gathered without Qt.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from ..core.practice import Prediction
from ..core.rotor import RotorSystem, Seal
from ..core.rotor_presets import RotorPreset, rotor_presets
from . import stability_figures
from .links import load_notes
from .rotor_practice import CLASSIC, RotorSetup
from .rotor_practice import PROBLEMS as ROTOR_PROBLEMS
from .trials_text import trials_html

TAB_STABILITY, TAB_WATERFALL = range(2)
PLAYBACK = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
REAL_TIME = PLAYBACK.index(1.0)
OIL_WHIRL, ASYMMETRIC, PARTIAL_RUB, FULL_RUB, SWIRL = (
    "Oil whirl (vertical rotor)",
    "Two-pole rotor (asymmetric shaft)",
    "Partial rub (½X)",
    "Full rub (a tight seal)",
    "Oil swirl λ = ½ (oil whip)",
)
PRESETS = (CLASSIC, SWIRL, OIL_WHIRL, ASYMMETRIC, PARTIAL_RUB, FULL_RUB)  # the rotors the page offers
TRIP = 10e-3  # m: the disk's whirl past which the run trips, as a machine's protection would stop it
# the old page's problems, and the seal's onset (#689 item 18)
MOVES = ("oil-whip", "internal-onset", "oil-damping", "gravity-critical", "rub-whirl", "cross-onset")


def _preset(name: str) -> RotorPreset:
    return next(p for p in rotor_presets() if p.name == name)


@dataclass(frozen=True)
class StabilityTrial(RotorSetup):
    """The page's state, and a trial: a rotor (a preset, what's changed on it), the speed it heads for
    (`target_rpm`, None: the preset's), the seal at the disk (its damping, swirl ratio and fixed cross-coupling;
    all None: the preset's seal, if any) and the bearings' swirl ratio where a trial sets them, the part picked
    (`stability.element_names`), the tab, the theory shown, the waterfall's scale (log or linear), the playback
    and the rate it changes speed at."""

    name: str = ""
    note: str = ""
    seal_c: float | None = None  # N·s/m
    seal_swirl: float | None = None  # λ
    seal_kxy: float | None = None  # N/m
    swirl: float | None = None  # the bearings' λ
    element: int = 0
    tab: int = TAB_STABILITY
    theory: bool = False
    log: bool = True  # the waterfall's scale
    playback: int = REAL_TIME
    ramp: float = 200.0  # rpm/s
    predict: Prediction | None = None  # asked once the reader has played

    def system(self) -> RotorSystem:
        s = super().system()
        if self.rotor is not None:  # the whole rotor, as it was changed
            return s
        if (self.seal_c, self.seal_swirl, self.seal_kxy) != (None, None, None):
            seal = s.seal or Seal()
            s = s.with_(
                seal=Seal(
                    k=seal.k,
                    c=seal.c if self.seal_c is None else self.seal_c,
                    kxy=seal.kxy if self.seal_kxy is None else self.seal_kxy,
                    swirl=seal.swirl if self.seal_swirl is None else self.seal_swirl,
                )
            )
        if self.swirl is not None:
            s = s.with_(
                bearing_a=replace(s.bearing_a, swirl=self.swirl), bearing_b=replace(s.bearing_b, swirl=self.swirl)
            )
        return s

    def running_rpm(self) -> float:
        return self.target_rpm if self.target_rpm is not None else self.base.target_rpm

    def top(self) -> float:
        """The speeds the plots show."""
        return self.top_rpm if self.top_rpm is not None else max(self.base.top_rpm / 2, 1.25 * self.running_rpm())


PRACTICE_SETUP = StabilityTrial

TRIALS = (
    StabilityTrial(
        name="Internal damping",
        note="The shaft's own material damping, 50 N·s/m at the disk, turns with it. Tap the disk at rest, at "
        "1000 and at 2000 rpm, each time held a second: the Stability tab lands how fast the forward whirl dies "
        "away, ζ 0.125, 0.075, 0.025, falling with the speed. Past 2526 rpm, above the 1584 rpm critical, it "
        "grows by itself, at the whirl's own 26.7 Hz, not the speed: the cross-coupled push on the free-body "
        "diagram, at right angles to the whirl, outruns the damping.",
        internal_damping=50.0,
        target_rpm=2000.0,
        top_rpm=4000.0,
        predict=Prediction(
            "The shaft's internal damping, 50 N·s/m at the disk, turns with it. Tapped at rest, at 1000 and at 2000 rpm, the forward whirl's damping…",
            (
                'grows with the speed',
                'stays the same',
                'falls with the speed',
            ),
            2,
            ordered=True,
            why=(
                'Internal damping turns with the shaft: the faster it spins, the less it resists the forward whirl, and past a speed it drives it.',
                'It resists the whirl only as the shaft turns relative to it: the faster the spin, the less it damps the forward whirl.',
                '',
            ),
        ),
    ),
    StabilityTrial(
        name="Pushed along its whirl",
        note="A fixed cross-coupled stiffness of 2 kN/m at the disk, as the steam round a turbine wheel gives "
        "one: it pushes the disk at right angles to its displacement, along its forward whirl. Tapped at 1000 "
        "rpm the forward whirl rings at ζ 0.0099, the backward one at 0.083, against the supports' 0.046 for "
        "both. Raise k<sub>xy</sub> to 3 kN/m and tap again: it grows, at ζ −0.0084.",
        seal_kxy=2000.0,
        target_rpm=1000.0,
        top_rpm=4000.0,
        element=3,
        predict=Prediction(
            "A fixed cross-coupled stiffness of 2 kN/m at the disk pushes it along its forward whirl. Tapped at 1000 rpm, against the supports' ζ = 0.046 for both, how do the whirls die away?",
            (
                'Both as before',
                'The forward one slower, the backward one faster',
                'The forward one faster, the backward one slower',
            ),
            1,
            why=(
                'The push is along the forward whirl: it feeds the forward one and works against the backward one.',
                '',
                'Pushing along the forward whirl feeds it: it dies away slower, and the backward one faster.',
            ),
        ),
    ),
    StabilityTrial(
        name="A seal's swirl",
        note="A seal at the disk, damping 100 N·s/m, its fluid swirling round at half the shaft's speed: a "
        "cross-coupling λ<i>c</i>Ω that grows with the speed. Running at 4000 rpm the disk whirls by itself, "
        "from 3657 rpm on. Cut the swirl with a swirl brake, λ to 0.25 (the Seal's boxes): it settles.",
        seal_c=100.0,
        seal_swirl=0.5,
        target_rpm=4000.0,
        top_rpm=8000.0,
        element=3,
        predict=Prediction(
            "The swirl brake halves the swirl, λ from 0.5 to 0.25. Where does the whirl start to grow now?",
            ("About twice as fast", "About the same speed", "A little faster"),
            0,
            why=(
                "",
                "The push along the whirl is λ<i>c</i>Ω: half the λ takes twice the speed to push as hard.",
                "The push along the whirl is λ<i>c</i>Ω: half the λ takes twice the speed, not a little more.",
            ),
        ),
    ),
    StabilityTrial(
        name="Oil whirl, then whip",
        preset=OIL_WHIRL,
        note="Upright in plain journal bearings, held at 3500 rpm. The oil swirls round at about half the shaft's "
        "speed, and so does the whirl it drives: in a few seconds the Waterfall tab shows it at ½X, 29.2 Hz, oil "
        "whirl, held by the film near its wall. Now raise the speed to 5000 rpm. Past about 3700 rpm, twice the "
        "first natural frequency, the line stops following the speed and stays at the rotor's 30.8 Hz: oil whip, "
        "growing on.",
        target_rpm=3500.0,
        top_rpm=6000.0,
        ramp=500.0,
        tab=TAB_WATERFALL,
        predict=Prediction(
            "Running up past twice the first natural frequency, what does the subsynchronous whirl's frequency do?",
            ("Stays at the natural frequency", "Stays at half the speed", "Drops away to nothing"),
            0,
            why=(
                "",
                "The swirl drives the whirl, but it can only grow at a frequency the rotor rings at: past twice it, "
                "the rotor's own.",
                "The whirl doesn't die away: past twice the natural frequency the swirl drives it harder.",
            ),
        ),
    ),
    StabilityTrial(
        name="A shaft stiffer one way",
        preset=ASYMMETRIC,
        note="A two-pole rotor's shaft, 15% stiffer about one axis than across it, laid horizontal. Held at 1580 "
        "rpm, between its two axes' critical speeds (1491 and 1665 rpm), <then>it grows, locked to the speed, until the "
        "run trips: from 1527 to 1631 rpm the damping can't hold it. Run it up to 3000 rpm instead and it passes "
        "through the band before it grows far; on the way its weight drives 2X, largest at 785 rpm, half the "
        "criticals.",
        target_rpm=1580.0,
        top_rpm=3000.0,
        ramp=500.0,
        tab=TAB_WATERFALL,
    ),
    StabilityTrial(
        name="Partial rub",
        preset=PARTIAL_RUB,
        note="A seal ring 385 µm round the disk, which sags 378 µm under its weight: above the critical it "
        "brushes the bottom of the ring. <then>Past about 4000 rpm it hits only every other turn, and the Waterfall "
        "shows ½X, 36.7 Hz at 4400 rpm, forward and backward alike: it bounces.",
        target_rpm=4400.0,
        top_rpm=6000.0,
        tab=TAB_WATERFALL,
    ),
    StabilityTrial(
        name="Full rub",
        preset=FULL_RUB,
        note="A tight ring, 30 µm round the disk, with dry friction μ = 0.3. Through the critical the whirl reaches "
        "it, and the friction on the rim, drawn as the ring's push, drags the disk backward round it: at 1545 rpm "
        "it flips into backward whirl at 227 Hz, far above the speed, the Waterfall's line on the backward side. "
        "The rim rolls round the ring, pushing it back millimeters past its clearance: dry whirl, which would "
        "wreck a machine.",
        target_rpm=2000.0,
        top_rpm=3000.0,
        tab=TAB_WATERFALL,
        predict=_preset(FULL_RUB).predict,
    ),
)

PROBLEMS = tuple(p for p in ROTOR_PROBLEMS if p.key in MOVES)

NOTES_HTML = load_notes("stability", figures=stability_figures.FIGURES, problems=PROBLEMS, trials=trials_html(TRIALS))

__all__ = ["CLASSIC", "MOVES", "NOTES_HTML", "PRACTICE_SETUP", "PROBLEMS", "TRIALS", "TRIP", "StabilityTrial"]
