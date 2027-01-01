"""Coordinates & bases' Things to try, practice problems, tips and notes (#478 Phase 4, page standard item 7).

Its state is `view_models/bases.py`'s `BasesTrial`; the app's page (`native/app/src/bases_page.rs`) binds its controls
to the Rust mirror of it and runs it live. A trial is a setup to go back to: it sets the masses, springs and arrows,
plucks the masses from `pluck` (or leaves them at rest), and says what to look for. Its prediction is asked only once
the reader has handled the masses (the app's `TrialBox`, `native/app/src/trials.rs`), about a case they haven't tried.

Working on it: `tests/numbers/test_numbers_bases.py` checks the trials' numbers, `tests/test_practice.py` the problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.bases import TwoMass, rayleigh_hz
from ..core.practice import Prediction, Problem, Question, number, pick
from ..view_models.bases import TAB_COUPLING, TAB_RAIL, BasesTrial
from . import bases_figures
from .links import load_notes, page_link
from .trials_text import trials_html

R = math.sqrt(0.5)
IN_PHASE, OPPOSED = (R, R), (R, -R)


def _modes(s: TwoMass) -> tuple[tuple[float, float], tuple[float, float]]:
    """The modes' arrows, of unit length, rounded so a trial's numbers print as its note says."""
    _, P = s.modes()
    return (round(float(P[0, 0]), 6), round(float(P[1, 0]), 6)), (round(float(P[0, 1]), 6), round(float(P[1, 1]), 6))


UNEQUAL = TwoMass(m2=2.0)

TRIALS = (
    BasesTrial(
        "Pluck one mass",
        "Only <m>m<sub>1</sub></m> pulled 50 mm and let go. The point traces a box on the plane, and the masses "
        "trade their swing: after 0.699 s <m>m<sub>1</sub></m> has nearly stopped and <m>m<sub>2</sub></m> swings "
        "with the energy, and it comes back every 1.398 s, <m>1/(f<sub>2</sub> − f<sub>1</sub>)</m>. The "
        "Coupling tab shows the energy pass from the motion of <m>m<sub>1</sub></m> to the motion of "
        "<m>m<sub>2</sub></m> and back, through the coupling spring.",
        pluck=(0.05, 0.0),
        tab=TAB_COUPLING,
        predict=Prediction(
            "Only m₁ pulled 50 mm and let go, m₂ at rest, the coupling spring between them. What does m₂ do?",
            (
                "Stays nearly still: the pull was on m₁",
                "Swings as much as m₁ from the start",
                "Slowly takes m₁'s swing, then gives it back",
            ),
            2,
            why=(
                "The coupling spring pulls on m₂ as soon as m₁ moves: m₂'s swing grows until it has nearly all of "
                "the energy, then hands it back.",
                "m₂ starts at rest and gains its swing over time: the energy crosses through the coupling spring, "
                "then comes back, over and over.",
                "",
            ),
        ),
    ),
    BasesTrial(
        "The arrows along the modes",
        "The same pluck, described along the modes: <m>v<sub>1</sub></m> at 45°, in phase, and "
        "<m>v<sub>2</sub></m> at 135°, opposed. <then>Both matrices are diagonal, <m>VᵀMV</m> = 1 kg and <m>VᵀKV</m> = "
        "400 and 600 N/m on the diagonal, and each coordinate's trace is one clean sine: 3.183 Hz and 3.898 Hz. "
        "On the Coupling tab the cross term is zero: the energy in each mode stays there, and none passes across. The motion is the same; "
        "only its description changed.",
        v1=IN_PHASE,
        v2=OPPOSED,
        pluck=(0.05, 0.0),
        tab=TAB_COUPLING,
    ),
    BasesTrial(
        "Pluck it along a mode",
        "Both masses pulled 35 mm the same way: the point is let go on mode 1's line, and it stays there, "
        "swinging back and forth along it at 3.183 Hz. The masses move together, the coupling spring never "
        "stretches, and nothing beats.",
        pluck=(0.035, 0.035),
        predict=Prediction(
            "Both masses pulled 35 mm the same way and let go together. What do they do?",
            (
                "Trade their swing back and forth, as when one is plucked",
                "Drift out of step, one swinging more than the other",
                "Swing together, in step, with nothing passing between them",
            ),
            2,
            why=(
                "Pulled the same way they start in a mode's shape: the coupling spring never stretches, so nothing "
                "passes across, and there's no beat.",
                "Equal masses pulled equally stay equal: that's mode 1's shape, and a mode keeps its shape as it "
                "swings.",
                "",
            ),
        ),
    ),
    BasesTrial(
        "Unequal masses",
        "<m>m<sub>2</sub></m> = 2 kg, the mode lines drawn and the arrows on them. <then>Both matrices are still "
        "diagonal, but the modes are no longer at right angles: mode 1 at 69.6°, mode 2 at 169.5°, 80.1° apart. "
        "They are orthogonal through <m>M</m>, <m>v<sub>1</sub>ᵀMv<sub>2</sub> = 0</m>, not in the plane. The "
        "frequencies are 2.421 and 3.624 Hz.",
        m2=2.0,
        v1=_modes(UNEQUAL)[0],
        v2=_modes(UNEQUAL)[1],
        modes=True,
        pluck=(0.05, 0.0),
    ),
    BasesTrial(
        "Coupled through the masses",
        "<m>m<sub>2</sub></m> = 2 kg again, the arrows at 45° and 135°. <then>With the walls' springs equal these are "
        "the springs' own directions: <m>VᵀKV</m> is diagonal, 400 and 600 N/m, but <m>VᵀMV</m> isn't, "
        "−0.5 kg off its diagonal, and the coordinates are coupled through the masses (dynamic coupling). Turn "
        "the arrows to 69.6° and 169.5° to uncouple both.",
        m2=2.0,
        v1=IN_PHASE,
        v2=OPPOSED,
        pluck=(0.05, 0.0),
    ),
    BasesTrial(
        "One arrow along x₁",
        "One arrow, <m>v<sub>1</sub></m> along <m>x<sub>1</sub></m>, a reduced basis: the masses are held to its "
        "line, so only <m>m<sub>1</sub></m> moves, on 500 N/m, at 3.559 Hz. That is Rayleigh's quotient of "
        "<m>v</m> = (1, 0), 11.8 % above the system's lowest frequency, 3.183 Hz. Turn the arrow and let each "
        "angle land its frequency on the One arrow tab: none comes in below 3.183 Hz, the lowest is along mode 1 "
        "(45°), and near it the error is tiny, 0.3 % at 38.7°. A reduced basis errs high, and a rough shape is "
        "nearly right.",
        rail=True,
        pluck=(0.05, 0.0),
        tab=TAB_RAIL,
        predict=Prediction(
            "The one arrow turned from along x₁ to 45°, so both masses move together. They swing…",
            ("slower", "at the same rate", "faster"),
            0,
            ordered=True,
            why=(
                "",
                "With one arrow the stiffness is vᵀKv over the mass vᵀMv, and both change with its angle: at "
                "45° the coupling spring isn't stretched.",
                "Along x₁ the coupling spring is stretched by m₁ alone; at 45° the masses move together and it's "
                "idle: less stiffness for the mass, so slower, 3.183 Hz, the slowest one arrow can give.",
            ),
        ),
    ),
    BasesTrial(
        "A stiffer coupling turns the modes",
        "<m>m<sub>2</sub></m> = 2 kg and the coupling spring 400 N/m, the mode lines drawn. <then>Mode 1 has turned "
        "from 69.6° to 53.8°: a stiffer coupling spring makes the masses move more nearly together. The "
        "frequencies are 2.534 and 4.896 Hz. Drag the ring on the coupling spring and watch the mode lines "
        "turn as it runs.",
        m2=2.0,
        k2=400.0,
        modes=True,
        pluck=(0.05, 0.0),
    ),
    BasesTrial(
        "Unequal masses, mass-weighted",
        "<m>m<sub>2</sub></m> = 2 kg, the arrows on the modes, and the plane mass-weighted: <m>x<sub>1</sub></m> "
        "drawn 0.841 times as long and <m>x<sub>2</sub></m> 1.189 times. The modes, 80.1° apart in <m>x</m>, "
        "are at right angles here: orthogonal through <m>M</m> is perpendicular once the plane is stretched by "
        "<m>√M</m>. The point's path is the same motion, drawn in <m>y</m>. Untick it to see the plane go back.",
        m2=2.0,
        v1=_modes(UNEQUAL)[0],
        v2=_modes(UNEQUAL)[1],
        modes=True,
        weighted=True,
        pluck=(0.05, 0.0),
        predict=Prediction(
            "m₂ = 2 kg, so in x the modes are 80.1° apart. On the plane mass-weighted, stretched by √M, the modes "
            "are drawn…",
            ("closer together than 90°", "at right angles", "further apart than 90°"),
            1,
            why=(
                "The weighting is made from the masses themselves: the modes are orthogonal through M, and in √M·x "
                "that is a right angle.",
                "",
                "In x they are 80.1° apart, but the weighted plane is stretched by the masses too, and there modes "
                "orthogonal through M are at 90°.",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _symmetric_pair(rng: np.random.Generator) -> Question:
    m = pick(rng, (0.5, 1, 2, 5))
    k = pick(rng, (200, 400, 1000))
    kc = pick(rng, (20, 50, 100, 300))
    s = TwoMass(m, m, k, kc, k)
    hz, _ = s.modes()
    return Question(
        f"Two {number(m)} kg masses are each tied to a wall by a {number(k)} N/m spring and to each other by a "
        f"{number(kc)} N/m spring. At what frequency do they swing in opposite directions?",
        float(hz[1]),
        f"Opposed, each mass stretches the coupling spring by twice its own motion: its stiffness is k + 2k<sub>c</sub> "
        f"= {number(k + 2 * kc)} N/m, so f₂ = √({number(k + 2 * kc)}/{number(m)})/2π = {number(float(hz[1]))} Hz. "
        f"In phase the coupling spring is idle: f₁ = √(k/m)/2π = {number(float(hz[0]))} Hz.",
        unit="Hz",
        setup=dict(m1=m, m2=m, k1=k, k2=kc, k3=k, pluck=(0.0, 0.0), v1=IN_PHASE, v2=OPPOSED, modes=True),
    )


def _beat_time(rng: np.random.Generator) -> Question:
    k = pick(rng, (200, 400, 1000))
    kc = pick(rng, (10, 20, 50, 100))
    s = TwoMass(1.0, 1.0, k, kc, k)
    hz, _ = s.modes()
    half = 1.0 / (2.0 * float(hz[1] - hz[0]))
    return Question(
        f"Two 1 kg masses are each tied to a wall by a {number(k)} N/m spring and to each other by a {number(kc)} N/m "
        "spring. One is pulled aside and let go. How long until the other swings with all the energy?",
        half,
        f"f₁ = √({number(k)})/2π = {number(float(hz[0]))} Hz, f₂ = √({number(k + 2 * kc)})/2π = "
        f"{number(float(hz[1]))} Hz. The two modes drift out of step at f₂ − f₁, so the energy is all across after "
        f"half a beat: 1/(2(f₂ − f₁)) = {number(half)} s.",
        unit="s",
        tolerance=0.03,
        setup=dict(k1=k, k2=kc, k3=k, pluck=(0.05, 0.0), tab=TAB_COUPLING),
    )


def _rail_frequency(rng: np.random.Generator) -> Question:
    m2 = pick(rng, (1, 2, 3))
    k2 = pick(rng, (50, 100, 200))
    r = pick(rng, (-1, 0.5, 1, 2))
    s = TwoMass(1.0, m2, 400.0, k2, 400.0)
    M, _, K = s.matrices()
    v = np.array([1.0, r])
    f = rayleigh_hz(v, M, K)
    kv, mv = float(v @ K @ v), float(v @ M @ v)
    return Question(
        f"Two masses, 1 kg and {number(m2)} kg, are tied to the walls by 400 N/m springs and to each other by "
        f"{number(k2)} N/m. They are held to move along the line x₂ = {number(r)} x₁. At what frequency do they swing?",
        f,
        f"Along v = (1, {number(r)}): vᵀKv = {number(kv)} N/m and vᵀMv = {number(mv)} kg, so ω² = "
        f"{number(kv / mv)} (Rayleigh's quotient) and f = {number(f)} Hz, between the free modes' "
        f"{number(float(s.modes()[0][0]))} and {number(float(s.modes()[0][1]))} Hz.",
        unit="Hz",
        setup=dict(m2=m2, k2=k2, rail=True, v1=(1.0 / math.hypot(1, r), r / math.hypot(1, r)), pluck=_along(r)),
    )


def _along(r: float) -> tuple[float, float]:
    """A 30 mm pluck along the line x₂ = r x₁."""
    h = math.hypot(1.0, r)
    return 0.03 / h, 0.03 * r / h


def _mode_shape(rng: np.random.Generator) -> Question:
    m2 = pick(rng, (2, 3, 4))
    kc = pick(rng, (50, 100, 200))
    s = TwoMass(1.0, m2, 400.0, kc, 400.0)
    hz, P = s.modes()
    w2 = float((2 * math.pi * hz[0]) ** 2)
    r = float(P[1, 0] / P[0, 0])
    return Question(
        f"Two masses, 1 kg and {number(m2)} kg, are tied to the walls by 400 N/m springs and to each other by "
        f"{number(kc)} N/m. In their first mode, how far does m₂ move for each meter m₁ moves (x₂/x₁)?",
        r,
        f"The first mode swings at f₁ = {number(float(hz[0]))} Hz, ω₁² = {number(w2)} rad²/s². Its first row, "
        f"(k₁ + k<sub>c</sub> − ω₁²m₁)x₁ = k<sub>c</sub>x₂, gives x₂/x₁ = ({number(400 + kc)} − {number(w2)})/"
        f"{number(kc)} = {number(r)}: both move the same way, the heavier mass the more, and the softer the coupling the more the "
        "slow mode keeps to it.",
        tolerance=0.03,
        setup=dict(m2=m2, k2=kc, v1=_modes(s)[0], v2=_modes(s)[1], modes=True, pluck=(0.0, 0.0)),
    )


def _energy_share(rng: np.random.Generator) -> Question:
    k = pick(rng, (200, 400, 1000))
    kc = pick(rng, (20, 50, 100, 300))
    s = TwoMass(1.0, 1.0, k, kc, k)
    hz, P = s.modes()
    w2 = (2 * math.pi * hz) ** 2
    q = P.T @ np.array([0.05, 0.0])
    energy = 0.5 * w2 * q**2
    share = 100 * float(energy[0] / energy.sum())
    return Question(
        f"Two 1 kg masses are each tied to a wall by a {number(k)} N/m spring and to each other by a {number(kc)} N/m "
        "spring. m₁ is pulled aside and let go, m₂ held at rest. What share of the energy is in the in-phase mode?",
        share,
        f"Let go at rest, all the energy is in the springs, ½Σω<sub>r</sub>²q<sub>r</sub>². Pulling m₁ alone puts "
        f"equal amounts along the arrows (1, 1) and (1, −1), so each mode's share goes as its ω²: k/(2k + 2k<sub>c</sub>) "
        f"= {number(k)}/{number(2 * k + 2 * kc)} = {number(share)} %. It stays there: the modes don't trade energy.",
        unit="%",
        setup=dict(k1=k, k2=kc, k3=k, v1=IN_PHASE, v2=OPPOSED, pluck=(0.05, 0.0), tab=TAB_COUPLING),
    )


COUPLINGS = ("Static: through the springs", "Dynamic: through the masses", "Both", "Neither: they're uncoupled")


def _coupling_kind(rng: np.random.Generator) -> Question:
    case = int(rng.integers(3))
    m2 = pick(rng, (2, 3, 4))
    setup: dict[str, object]
    if case == 0:
        prompt, answer = "each mass's own displacement, x₁ and x₂", 0
        setup = dict(m2=m2)
        working = "The masses' matrix is diagonal, M itself; the coupling spring couples K: static coupling."
    elif case == 1:
        prompt, answer = "the arrows (1, 1) and (1, −1)", 1
        setup = dict(m2=m2, v1=IN_PHASE, v2=OPPOSED)
        working = (
            "With equal walls' springs these are K's own directions, so VᵀKV is diagonal; but with unequal "
            f"masses VᵀMV has (1 − {number(m2)})/2 off its diagonal: dynamic coupling."
        )
    else:
        prompt, answer = "the system's two mode shapes", 3
        a, b = _modes(TwoMass(m2=m2))
        setup = dict(m2=m2, v1=a, v2=b, modes=True)
        working = "The modes are orthogonal through both M and K, so both matrices are diagonal: uncoupled."
    return Question(
        f"Two masses, 1 kg and {number(m2)} kg, between walls with equal 400 N/m springs and a 100 N/m spring between "
        f"them, are described in {prompt}. How are the coordinates coupled?",
        answer,
        working,
        choices=COUPLINGS,
        why=tuple(
            ""
            if i == answer
            else {
                0: "Look at VᵀMV: is it diagonal in these coordinates?",
                1: "Look at VᵀKV: does the coupling spring still show off its diagonal?",
                2: "One of the two matrices is diagonal here: work out each.",
                3: "Only the modes make both matrices diagonal at once.",
            }[i]
            for i in range(4)
        ),
        setup=setup | dict(pluck=(0.05, 0.0)),
    )


PROBLEMS = tuple(
    Problem(key, title, "bases_page", f"See {page_link('bases_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("symmetric-pair", "A symmetric pair", "modes", "The modes", _symmetric_pair),
        ("beat-time", "The energy passing across", "energy", "The energy along each arrow", _beat_time),
        ("rail-frequency", "One arrow", "rail", "One arrow: a reduced basis, and Rayleigh's quotient", _rail_frequency),
        ("coupling-kind", "Which coupling?", "coupling", "Coupling belongs to the description", _coupling_kind),
        ("mode-shape", "A mode's shape", "modes", "The modes", _mode_shape),
        ("energy-share", "Each mode's energy", "energy", "The energy along each arrow", _energy_share),
    )
)

TIPS = {
    "m1": "<p>The left mass. Drag the ring on it up for a heavier one as it runs: the extra is caught at rest, the "
    "momentum kept.</p>",
    "m2": "<p>The right mass.</p>",
    "k1": "<p>The spring from the left wall to m₁. Drag the ring on it up for a stiffer one as it runs.</p>",
    "k2": "<p>The coupling spring between the masses: with none, each mass would swing on its own.</p>",
    "k3": "<p>The spring from m₂ to the right wall.</p>",
    "c": "<p>A viscous damper beside each of the three springs, each this strong.</p>",
    "rail": "<p>Keep v₁ alone, a reduced basis: with one coordinate the masses can only move along v₁'s line, and "
    "they swing at its Rayleigh's quotient. Ticked as it runs, the point is moved to the nearest place on the "
    "line; drag the arrow to turn it.</p>",
    "modes": "<p>Draw the two mode directions on the plane. Arrows dragged near a mode (or an axis) snap onto it "
    "either way.</p>",
    "weighted": "<p>Draw the plane mass-weighted, each axis scaled by √(m/m̄), m̄ = √(m₁m₂): the kinetic energy is "
    "then the point's speed squared, and the modes, orthogonal through M, are at right angles whatever the "
    "masses. Drags on the plane work as before.</p>",
    "theory": "<p>Draw Rayleigh's quotient for every angle over the points, with f₁ and f₂ and the modes' angles.</p>",
}

NOTES_HTML = load_notes("bases", figures=bases_figures.FIGURES, trials=trials_html(TRIALS))
