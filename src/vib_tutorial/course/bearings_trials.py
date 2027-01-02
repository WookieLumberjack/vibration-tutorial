"""The Bearings page's Things to try and practice problems (#478 Phase 5): its state (Defaults, trials and problems
share it), the seven trials and its problems.

The state is a `rotor_practice.RotorSetup` (a rotor and what's changed on it) with the page's own fields: the
bearings' oil film (length, diameter, clearance, viscosity) or magnet (gains, bias, amplifier), both bearings alike,
the part picked, the tab, the theory, the shaker and the playback. Its rotors: the Jeffcott rotor in plain journal
bearings (horizontal, the bearings carrying its weight) and in active magnetic bearings (`MAGNETIC`, the disk at
midspan, so each journal carries half its weight; not one of `rotor_presets`). `tests/test_live_bearing.py` checks
the trials' numbers and the problems; `NOTES_HTML`, the Theory (`theory/bearings.html`), gathered without Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from ..core.fluid_bearing import JournalBearing, attitude, eccentricity
from ..core.magnetic_bearing import MagneticBearing
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, pick, rounded
from ..core.rotor import Bearing, RotorSystem
from ..core.rotor_presets import RotorPreset
from ..core.rotor_simulator import RPM
from ..core.rotor_stability import stability_onset
from ..view_models.text import number
from . import bearings_figures, rotor_figures
from .links import load_notes, page_link
from .rotor_practice import RotorSetup
from .trials_text import trials_html

PAGE = "bearings_page"
TAB_FILM, TAB_MAGNET = range(2)
PLAYBACK = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0)
REAL_TIME = PLAYBACK.index(1.0)
JOURNAL, MAGNETIC = "Journal bearings (oil whip)", "Magnetic bearings (midspan)"
PRESETS = (JOURNAL, MAGNETIC)  # the rotors the page offers

TIPS = {
    "preset": "<p>The Jeffcott rotor in plain journal bearings, carried on a film of oil, or in active magnetic "
    "bearings, held by electromagnets a controller sets. Changing it starts again, held until Start.</p>",
    "speed": "<p>The speed the rotor heads for. Hold one a second and the Fluid film tab lands the journal's "
    "place.</p>",
    "element": "<p>The part to change: the rotor (its mass, which the bearings carry, and its unbalance) or the "
    "bearings, both alike.</p>",
    "theory": "<p>Draw what the theory predicts beside your points.</p>",
    "clear": "<p>Forget the measured points.</p>",
    "shaking": "<p>Shake journal A sideways with a steady 2 N at the frequency set: half a second later the "
    "bearing's push back, as a spring and a damper, lands on the plot.</p>",
    "shake_hz": "<p>The shaker's frequency. Change it as it runs to land another point.</p>",
}
LOCUS_TIP = (
    "<p>Where journal A's center settles in its clearance, built by hand: hold a speed a second and its place lands "
    "here, a point per speed. The circle is the clearance: on it, the journal touches the bearing. The load is "
    "down, the shaft turns counterclockwise. Points on a rotor since changed are paler. <i>Show the theory</i> "
    "draws the short bearing's locus: every short bearing's journal sits on this one curve.</p>"
)
STIFFNESS_TIP = (
    "<p>The magnetic bearing's push back on the journal, as a spring k and a damper c, a point per shaking "
    "frequency, built by hand. <i>Show the theory</i> draws the controller's: its damping turns negative where "
    "the amplifier's lag is too much.</p>"
)
STRIP_TIP = "<p>Journal A's place in its bearing, sideways (x) and up and down (y), each change marked.</p>"
FORCES_TIP = (
    "<p>Journal A cut free, seen end on, the shaft turning counterclockwise: the bearing's push (the film's "
    "pressure added up, or the magnets' pull), the shaft's (holding the rest of the rotor to it), its weight, "
    "the shaker's and your own. They add up to its mass times its acceleration, nearly nothing once it settles: "
    "the bearing then carries what the shaft brings it.</p>"
)

TRIALS_TIP = (
    "<p>Setups to come back to, each showing how a bearing carries the shaft. Once you've handled the rotor, "
    "some ask you to predict what you'll see first.</p>"
)
RESET_TIP = "<p>Start the rotor again from rest, held until started; your points are kept.</p>"
TRIP = 10e-3  # m: the disk's whirl past which the run trips
SHAKE = 2.0  # N: the shaker's amplitude, along x
FILM_FIELDS = ("bearing_length", "bearing_diameter", "clearance", "viscosity")
MAGNET_FIELDS = ("kp", "ki", "kd", "bias", "amplifier_hz")
MAGNETIC_ROTOR = RotorSystem(
    bearing_a=Bearing(magnet=MagneticBearing()), bearing_b=Bearing(magnet=MagneticBearing()), gravity=9.81
)
MAGNETIC_PRESET = RotorPreset(
    MAGNETIC,
    MAGNETIC_ROTOR,
    10_000.0,
    3000.0,
    "The Jeffcott rotor floating in active magnetic bearings, horizontal: the integral holds each journal at the "
    "center under half the rotor's weight.",
)


@dataclass(frozen=True)
class BearingsTrial(RotorSetup):
    """The page's state, and a trial: a rotor (`JOURNAL` or `MAGNETIC`, what's changed on it), the speed it heads
    for (None: the rotor's), the bearings' film or magnet (None: as the rotor has them, both bearings alike), the part
    picked, the tab, the theory shown, the shaker (on or off, and its frequency) and the playback and ramp."""

    preset: str = JOURNAL
    name: str = ""
    note: str = ""
    bearing_length: float | None = None  # m, L
    bearing_diameter: float | None = None  # m, D
    clearance: float | None = None  # m, c
    viscosity: float | None = None  # Pa·s, μ_oil
    kp: float | None = None  # A/m
    ki: float | None = None  # A/(m·s)
    kd: float | None = None  # A·s/m
    bias: float | None = None  # A
    amplifier_hz: float | None = None  # Hz
    element: int = 0
    tab: int = TAB_FILM
    theory: bool = False
    shaking: bool = False  # the shaker on journal A, SHAKE N along x
    shake_hz: float = 100.0  # at this frequency
    playback: int = REAL_TIME
    ramp: float = 500.0  # rpm/s
    predict: Prediction | None = None  # asked once the reader has played

    @property
    def base(self) -> RotorPreset:
        return MAGNETIC_PRESET if self.preset == MAGNETIC else super().base

    def system(self) -> RotorSystem:
        s = super().system()
        if self.rotor is not None:  # the whole rotor, as it was changed
            return s
        film = {f.split("_")[-1]: v for f in FILM_FIELDS if (v := getattr(self, f)) is not None}
        magnet = {f: v for f in MAGNET_FIELDS if (v := getattr(self, f)) is not None}

        def bearing(b: Bearing) -> Bearing:
            if b.film is not None and film:
                return replace(b, film=replace(b.film, **film))
            if b.magnet is not None and magnet:
                changes: dict[str, Any] = magnet  # every one a float
                return replace(b, magnet=replace(b.magnet, **changes))
            return b

        return s.with_(bearing_a=bearing(s.bearing_a), bearing_b=bearing(s.bearing_b))

    def running_rpm(self) -> float:
        return self.target_rpm if self.target_rpm is not None else self.base.target_rpm

    def top(self) -> float:
        return self.top_rpm if self.top_rpm is not None else self.base.top_rpm


PRACTICE_SETUP = BearingsTrial

TRIALS = (
    BearingsTrial(
        name="Off center, sideways",
        note="Each plain journal bearing (D 10 mm, L 5 mm, clearance 15 µm, oil of 30 mPa·s) carries half the "
        "rotor's weight, 5.9 N. Held at 1000 rpm the journal settles 48% of its clearance off center (ε = 0.478), "
        "not straight below it but 55° round from the load line, the way the shaft turns: the film's pressure, "
        "drawn round the journal, lifts it by pushing sideways. Hold the speed a second and the Fluid film tab "
        "lands its place.",
        target_rpm=1000.0,
        predict=Prediction(
            'Held at 1000 rpm, each bearing carrying 5.9 N downward. Where does the journal settle in its clearance?',
            (
                'Straight below the center',
                'Off center, partway round from straight below, the way the shaft turns',
                'At the center',
            ),
            1,
            why=(
                "The film's pressure doesn't just push back up: drawn round the journal, it pushes sideways too, so the journal sits round from the load line.",
                '',
                'A film lifts by its wedge: it carries a load only off center, the gap narrowing where the pressure builds.',
            ),
        ),
    ),
    BearingsTrial(
        name="Up the locus",
        note="Hold 500, 1000, 2000 and 3000 rpm in turn, a few seconds each: <then>each speed lands a point, ε = 0.61 at "
        "46° from the load line rising to 0.248 at 72°, on the short bearing's locus (Show the theory). Faster, the "
        "journal climbs toward the center and swings round: a short bearing's journal always lies on this one "
        "curve, wherever its speed and load put it.",
        target_rpm=500.0,
        theory=True,
    ),
    BearingsTrial(
        name="A heavier rotor",
        note="A 4 kg disk loads each bearing with 20.6 N: held at 1000 rpm the journal sinks to ε = 0.697, only 39° "
        "round. The film stiffens as the journal nears the wall, so the eight coefficients grow with the load.",
        target_rpm=1000.0,
        disc_mass=4.0,
        predict=Prediction(
            'A 4 kg disk loads each bearing with 20.6 N instead of 5.9 N, held at 1000 rpm. Where does the journal settle?',
            (
                'Lower, nearer the wall, and less far round',
                'Higher, nearer the center',
                'Where it was',
            ),
            0,
            why=(
                '',
                'A heavier load needs more pressure, which the film makes only in a narrower gap: the journal sinks.',
                "The film's lift grows as the gap narrows: a heavier load pushes the journal down until the two balance.",
            ),
        ),
    ),
    BearingsTrial(
        name="Push it, past the onset",
        note="At 3000 rpm push the journal (drag it on the drawing) and let go: it spirals back to its place. Past "
        "3576 rpm, a little below twice the rotor's critical, the film's sideways push outruns its damping: run at "
        "4000 rpm and in a few seconds the journal circles at about 25 Hz, the rotor's own whirl, not ½X's 33 Hz, "
        "nearly touching its wall: oil whip, held there by the film's stiffening.",
        target_rpm=3000.0,
        top_rpm=6000.0,
        predict=Prediction(
            'At 3000 rpm, push the journal off its place and let go. What does it do?',
            (
                'Spirals back to its place',
                'Circles on, whipping round its clearance',
                'Stays where it was pushed',
            ),
            0,
            why=(
                '',
                "At 3000 rpm the film's damping still outruns its sideways push: it spirals back. Whip sets in only faster.",
                'The film pushes it back: its stiffness returns it, spiraling in as its damping takes the energy.',
            ),
        ),
    ),
    BearingsTrial(
        name="Held in the middle",
        preset=MAGNETIC,
        note="The same rotor in active magnetic bearings: four electromagnets round each journal, a sensor and a "
        "controller setting their currents. At 3000 rpm the journal stays within a few µm of the center, the "
        "integral pulling it back under its 5.9 N, with a steady 0.29 A of control current added to the upper "
        "magnet and taken from the lower.",
        target_rpm=3000.0,
        tab=TAB_MAGNET,
        element=1,
        predict=Prediction(
            'In magnetic bearings at 3000 rpm, the journal under its 5.9 N share of the weight. Where does it sit?',
            (
                'Sagging below the center, as on a spring',
                'Within a few µm of the center',
                'On its backup bearing',
            ),
            1,
            why=(
                "The controller's integral pulls it back under a steady load until it's centered: a steady current in the upper magnet holds the weight.",
                '',
                "The controller holds it up: its current outpulls the magnets' negative stiffness and the weight, and the integral centers it.",
            ),
        ),
    ),
    BearingsTrial(
        name="Too little gain",
        preset=MAGNETIC,
        note="The magnets pull the journal toward whichever is nearer, a negative stiffness k<sub>m</sub> of 20.1 "
        "kN/m. With the proportional gain at 0.8 A/mm the current can't outpull them (k<sub>i</sub>k<sub>p</sub> "
        "&lt; k<sub>m</sub>): <then>the journal falls and lands on its backup bearing within a second. 1 A/mm is the "
        "least, and the integral's and the amplifier's lags ask for more.",
        target_rpm=0.0,
        kp=800.0,
        tab=TAB_MAGNET,
        element=1,
    ),
    BearingsTrial(
        name="A slow amplifier",
        preset=MAGNETIC,
        note="The shaker pushes journal A at 100 Hz: once it has run half a second <then>the Magnetic tab lands the "
        "bearing's push back as a spring, 58.8 kN/m, and a damper, 85.9 N·s/m. Try 300, 1000 and 1500 Hz: the "
        "spring stiffens, but the damper falls, and past 1297 Hz the amplifier's lag turns it negative. Now slow "
        "the amplifier to 100 Hz: its lag turns the damping negative at every frequency, and the rotor whirls at "
        "107 Hz until a journal lands.",
        target_rpm=0.0,
        shaking=True,
        tab=TAB_MAGNET,
        element=1,
        theory=True,
    ),
)


# ------------------------------------------------------------------ problems
def _attitude(rng: np.random.Generator) -> Question:
    eps = pick(rng, (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8))
    chi = math.degrees(attitude(eps))
    return Question(
        f"A short plain journal bearing carries its load with the journal {number(100 * eps)}% of its clearance off "
        "center (ε = " + number(eps) + "). How far round from the load line, in degrees, does the journal sit?",
        chi,
        f"tan χ = π√(1 − ε²)/(4ε) = {number(math.tan(math.radians(chi)))}, so χ = {number(chi)}°, turned the way the "
        "shaft spins.",
        unit="°",
    )


def _eccentricity(rng: np.random.Generator) -> Question:
    load = pick(rng, (5.0, 10.0, 20.0))
    rpm = pick(rng, (1000.0, 2000.0, 3000.0))
    mu = pick(rng, (0.01, 0.03))
    f = JournalBearing(viscosity=mu, load=load)
    ss = float(f.modified_sommerfeld(rpm / RPM))
    eps = eccentricity(ss)
    return Question(
        f"A short plain bearing, D = 10 mm, L = 5 mm, c = 15 µm, with oil of {number(mu * 1e3)} mPa·s, carries "
        f"{number(load)} N at {number(rpm)} rpm. Its Ocvirk number S<sub>s</sub> = DΩμL³/(8Wc²) is {number(ss)}. "
        "What is its eccentricity ε?",
        eps,
        f"Solve S<sub>s</sub>ε√(π²(1 − ε²) + 16ε²) = (1 − ε²)² for ε: ε = {number(eps)}.",
        tolerance=0.02,
    )


def _min_gain(rng: np.random.Generator) -> Question:
    gap, bias = pick(rng, (0.5e-3, 1e-3)), pick(rng, (0.5, 1.0, 2.0))
    m = MagneticBearing(gap=gap, bias=bias)
    kp = m.negative_stiffness / m.current_gain
    return Question(
        f"A magnet pair with air gaps of {number(gap * 1e3)} mm and a bias of {number(bias)} A has a negative "
        f"stiffness k<sub>m</sub> = {number(m.negative_stiffness)} N/m and a current gain k<sub>i</sub> = "
        f"{number(m.current_gain)} N/A. What is the least proportional gain k<sub>p</sub> (A/mm) that holds the "
        "journal?",
        kp / 1e3,
        "The current has to push back harder than the magnets pull: k<sub>i</sub>k<sub>p</sub> &gt; k<sub>m</sub>, so "
        f"k<sub>p</sub> &gt; k<sub>m</sub>/k<sub>i</sub> = {number(kp / 1e3)} A/mm: i<sub>0</sub>/s<sub>0</sub>, "
        "whatever the magnets' size and turns. (The integral's and the amplifier's lags ask for a little more.)",
        unit="A/mm",
    )


def _net_stiffness(rng: np.random.Generator) -> Question:
    bias, kp = pick(rng, (0.5, 1.0, 2.0)), pick(rng, (3.0, 3.5, 5.0))
    m = MagneticBearing(bias=bias)
    km, ki = rounded(m.negative_stiffness), rounded(m.current_gain)  # as printed
    net = ki * kp * 1e3 - km
    return Question(
        f"A magnet pair with 1 mm air gaps and a bias of {number(bias)} A has a negative stiffness k<sub>m</sub> = "
        f"{number(km)} N/m and a current gain k<sub>i</sub> = {number(ki)} N/A. Run with a proportional gain of "
        f"{number(kp)} A/mm, what stiffness (kN/m) does the bearing hold the journal with?",
        net / 1e3,
        "The current pushes back with k<sub>i</sub>k<sub>p</sub> and the magnets pull with k<sub>m</sub>: "
        f"k<sub>i</sub>k<sub>p</sub> − k<sub>m</sub> = {number(ki)} × {number(kp * 1e3)} − {number(km)} = "
        f"{number(net / 1e3)} kN/m. Below the integral's corner it is stiffer, and the derivative adds the damping.",
        unit="kN/m",
    )


def _skew(rng: np.random.Generator) -> Question:
    rpm = pick(rng, (2000.0, 3000.0, 5000.0))
    cxx, cyy = pick(rng, (5.0, 10.0, 20.0)), pick(rng, (10.0, 20.0, 40.0))
    omega = rpm / RPM
    skew = 0.5 * omega * (cxx + cyy) * 1e3
    return Question(
        f"A short plain bearing at {number(rpm)} rpm has direct damping coefficients c<sub>xx</sub> = {number(cxx)} "
        f"and c<sub>yy</sub> = {number(cyy)} kN·s/m. What is its cross-coupling's skew part, k<sub>xy</sub> − "
        "k<sub>yx</sub>, in MN/m?",
        skew / 1e6,
        f"For the short bearing k<sub>xy</sub> − k<sub>yx</sub> = ½Ω(c<sub>xx</sub> + c<sub>yy</sub>) at every load: "
        f"Ω = {number(rpm)} rpm = {number(omega)} rad/s, so ½ × {number(omega)} × {number((cxx + cyy) * 1e3)} = "
        f"{number(skew / 1e6)} MN/m. It is the oil swirling round at half the shaft's speed, λ = ½.",
        unit="MN/m",
    )


def _below_whip(rng: np.random.Generator) -> Question:
    run = pick(rng, (4000.0, 4500.0, 5000.0))
    lowest = rounded(1.05 * run)
    top = 12_000.0 / RPM

    def onset(t: BearingsTrial) -> float:
        o = stability_onset(t.system(), top)
        return math.inf if o is None else o.omega * RPM

    def goal(t: BearingsTrial) -> tuple[Requirement, ...]:
        s = t.system()
        f = s.bearing_a.film
        assert f is not None, "the journal-bearing rotor"
        eps = f.with_load(abs(s.bearing_loads[0])).on_rotor(run / RPM).eccentricity
        return (
            kept("Disk mass", s.disc_mass, 1.0, "kg"),
            kept("Journal diameter D", f.diameter * 1e3, 10.0, "mm"),
            kept("Oil viscosity", f.viscosity * 1e3, 30.0, "mPa·s"),
            at_least("The whip's onset", onset(t), lowest, "rpm"),
            at_most("The journal's eccentricity at the running speed", eps, 0.8),
        )

    return Question(
        f"The 1 kg rotor in its plain bearings (D = 10 mm, oil of 30 mPa·s) is to run at {number(run)} rpm, its "
        f"oil whip's onset at least 5% above that ({number(lowest)} rpm), the journal no more than 0.8 of its "
        "clearance off center there. Choose the bearings' clearance and length.",
        0,
        "A heavily loaded film resists whirl: the journal sits low in its clearance, where the film's direct "
        "stiffness and damping outgrow its sideways push. So a shorter or looser bearing, carrying the same load on "
        "less film, whips later, but sinks nearer the wall. L = 2.5 mm with c = 25 µm whips only at 5720 rpm, the "
        "journal at ε = 0.73 to 0.76.",
        setup={"preset": JOURNAL, "target_rpm": run},
        goal=goal,
        design={"preset": JOURNAL, "bearing_length": 2.5e-3, "clearance": 25e-6, "target_rpm": run},
    )


PROBLEMS = tuple(
    Problem(key, title, PAGE, f"See {page_link(PAGE, anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("attitude", "The attitude angle", "film", "The fluid-film bearing", _attitude),
        ("eccentricity", "Where the journal sits", "film", "The fluid-film bearing", _eccentricity),
        ("magnet-gain", "Enough gain to hold it", "magnetic", "Active magnetic bearings", _min_gain),
        ("below-whip", "Spec: below oil whip", "film", "The fluid-film bearing", _below_whip),
        ("net-stiffness", "The magnets' net stiffness", "magnetic", "Active magnetic bearings", _net_stiffness),
        ("skew", "The film's cross-coupling", "coefficients", "Its springs and dampers", _skew),
    )
)

NOTES_HTML = load_notes(
    "bearings",
    figures={**rotor_figures.FIGURES, **bearings_figures.FIGURES},
    problems=PROBLEMS,
    trials=trials_html(TRIALS),
)

__all__ = [
    "JOURNAL",
    "MAGNETIC",
    "NOTES_HTML",
    "PRACTICE_SETUP",
    "PRESETS",
    "PROBLEMS",
    "SHAKE",
    "TRIALS",
    "TRIP",
    "BearingsTrial",
]
