"""State-space modes' Things to try, practice problems, tips and notes (#478 Phase 4, page standard item 7).

Its state is `view_models/state_space.py`'s `StateTrial`; the app's page (`native/app/src/state_page.rs`) binds its
controls to the Rust mirror of it and runs it live. A trial is a setup to go back to: it sets the masses, springs,
dampers and the planes' basis, starts the masses from one of `STARTS` (or leaves them at rest), and says what to look
for. Its prediction is asked only once the reader has handled the masses (the app's `TrialBox`,
`native/app/src/trials.rs`), about a case they haven't tried.

Working on it: `tests/numbers/test_numbers_state_space.py` checks the trials' numbers, `tests/test_practice.py` the problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.bases import TwoMass
from ..core.practice import Prediction, Problem, Question, number, pick, rounded
from ..core.state_modes import state_modes
from ..view_models.state_space import (
    MASS,
    OWN,
    STATE,
    TAB_MATRICES,
    TAB_SIZES,
    UNDAMPED,
    StateTrial,
)
from . import state_space_figures
from .links import load_notes, page_link
from .trials_text import trials_html

UNDAMPED_ONE, UNDAMPED_TWO, STATE_ONE, STATE_TWO, M1_PULLED = range(5)  # the starts, as STARTS

TRIALS = (
    StateTrial(
        "Each mass's own coordinates",
        "<m>m<sub>1</sub></m> pulled 30 mm and let go, each plane one mass's <m>x</m> and <m>ẋ/ω̂</m>. <then>Both planes "
        "move, and in step with each other: the coupling spring and the dampers pass the motion from one mass to the "
        "other, and <m>T<sup>−1</sup>AT</m> shows it in red, in both off-diagonal blocks. This is the state as the "
        "equations first give it.",
        basis=MASS,
        start=M1_PULLED,
    ),
    StateTrial(
        "The dampers couple the modes of M and K",
        "Started in mode 2 of <m>M</m> and <m>K</m>, the last page's mode, with mode 1's pair at zero. On the Sizes "
        "tab, mode 1's pair (thin) climbs from nothing to 1.48 mm in 0.41 s: the dampers pass motion from "
        "mode 2 to mode 1, through the one red term left in each velocity row of <m>T<sup>−1</sup>AT</m>. The springs "
        "no longer couple these coordinates; the dampers still do.",
        basis=UNDAMPED,
        start=UNDAMPED_TWO,
        tab=TAB_SIZES,
        predict=Prediction(
            "Started in mode 2 of M and K, mode 1's pair at zero, with dampers that don't follow M and K. What does "
            "mode 1's pair do?",
            (
                "Stays at zero: the modes of M and K are uncoupled",
                "Climbs from zero, fed by mode 2",
                "Grows without end",
            ),
            1,
            why=(
                "The modes of M and K uncouple the springs, not these dampers: the term left in each velocity row of "
                "T⁻¹AT passes motion from mode 2 to mode 1.",
                "",
                "The dampers only take energy out: what they pass to mode 1 is a little of mode 2's, and it dies away "
                "with the rest.",
            ),
        ),
    ),
    StateTrial(
        "The same start, in the state-space modes",
        "The same start, now in <m>A</m>'s own modes. <then>Mode 1's pair starts at 0.99 mm, not zero, since the last "
        "page's mode 2 isn't quite one of these, but nothing passes between the pairs: on the Sizes tab both are "
        "straight lines on the log axis, each shrinking as <m>e<sup>σt</sup></m>, mode 1 at <m>σ</m> = −0.358 /s and "
        "mode 2 at −1.14 /s. <m>T<sup>−1</sup>AT</m> is two blocks, and nothing else.",
        basis=STATE,
        start=UNDAMPED_TWO,
        tab=TAB_SIZES,
    ),
    StateTrial(
        "One state-space mode alone",
        "Started in state-space mode 2 itself, the masses moving as well as pulled. <then>Mode 1's plane stays still at "
        "its center, and mode 2's point spirals in, clockwise, turning at 3.619 Hz and shrinking at <m>σ</m> = "
        "−1.14 /s. Switch the basis to the modes of <m>M</m> and <m>K</m> as it runs: now mode 1's pair wobbles, "
        "at mode 2's frequency, where the dampers drag it.",
        basis=STATE,
        start=STATE_TWO,
    ),
    StateTrial(
        "A symmetric pair",
        "Both masses 1 kg, with the same dampers. <then>Now the damping is proportional, <m>C = −3M + 0.01K</m>, and the "
        "modes of <m>M</m> and <m>K</m> uncouple them too: started in mode 2, mode 1's pair stays at zero on the Sizes "
        "tab, and <m>T<sup>−1</sup>AT</m> has no red. The shapes are real (the Matrices tab): the masses move exactly "
        "together or exactly opposed.",
        m2=1.0,
        basis=UNDAMPED,
        start=UNDAMPED_TWO,
        tab=TAB_SIZES,
    ),
    StateTrial(
        "Heavier dampers: complex shapes",
        "Each damper 5 N·s/m. In mode 1, <m>m<sub>2</sub></m> lags <m>m<sub>1</sub></m> by 18.8°: the masses don't "
        "reach their peaks together, so on the plane of <m>x<sub>1</sub></m> and <m>x<sub>2</sub></m> the mode "
        "alone traces an ellipse, not a line, spanned by <m>Re ψ</m> and <m>Im ψ</m>. On the Matrices tab, "
        "mode 1's shape draws each mass's part of <m>ψ</m> as an arrow: they point apart by the lag.",
        c=5.0,
        basis=STATE,
        start=STATE_ONE,
        predict=Prediction(
            "Each damper 5 N·s/m, not in proportion to M and K. In mode 1, how do the two masses move?",
            (
                "Exactly together, reaching their peaks at the same moment",
                "Together, but m₂ a little behind m₁",
                "Exactly opposed",
            ),
            1,
            why=(
                "That's a proportionally damped mode, whose shape is real. These dampers don't follow M and K, and "
                "they pull the masses out of step: m₂ lags.",
                "",
                "In mode 1 the masses move the same way; with these dampers m₂ just lags behind m₁.",
            ),
        ),
    ),
    StateTrial(
        "Find A's modes by hand",
        "Each damper 3 N·s/m, started in <m>A</m>'s mode 1, and seen in your own shapes, which start as the modes of "
        "<m>M</m> and <m>K</m>. <then>Only mode 1 runs, yet your mode 2's plane moves: your mode 1 isn't quite it. On the "
        "Matrices tab, drag mode 1's <m>m<sub>2</sub></m> arrow and watch the red under its columns of "
        "<m>T<sup>−1</sup>AT</m>: only one shape clears it, and there your mode 2's plane falls still (start again "
        "from State-space mode 1 as often as you like). Then find mode 2's. How far from the modes of <m>M</m> and "
        "<m>K</m> did you have to turn them?",
        c=3.0,
        basis=OWN,
        start=STATE_ONE,
    ),
    StateTrial(
        "Each damper at 20 N·s/m",
        "Each damper 20 N·s/m: <then>past 18.8 N·s/m mode 2 no longer swings. Its two eigenvalues are real, −15.4 and "
        "−31.4 /s, and its block in <m>T<sup>−1</sup>AT</m> is just those two decay rates: its plane shows its point "
        "sliding into the center without turning. Mode 1 still spirals, at 2.276 Hz.",
        c=20.0,
        basis=STATE,
        start=STATE_TWO,
        predict=Prediction(
            "Each damper raised to 20 N·s/m, started in state-space mode 2. What does mode 2's plane show now?",
            (
                "Its point spirals in faster",
                "Its point slides into the center without turning",
                "Its point spirals out",
            ),
            1,
            why=(
                "Past 18.8 N·s/m mode 2's eigenvalues are both real, −15.4 and −31.4 /s: no imaginary part, so no "
                "turning, only two decays.",
                "",
                "The dampers only take energy out: both eigenvalues are negative, so it shrinks; past 18.8 N·s/m it "
                "stops turning as well.",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ the practice problems


def _damping_ratio(rng: np.random.Generator) -> Question:
    sigma = pick(rng, (-0.5, -1.0, -2.0, -4.0))
    omega = pick(rng, (10.0, 15.0, 20.0, 30.0))
    zeta = -sigma / math.hypot(sigma, omega)
    return Question(
        f"A mode's eigenvalues are λ = {number(sigma)} ± {number(omega)}i /s. What is its damping ratio ζ, in %?",
        100 * zeta,
        f"|λ| = √({number(sigma)}² + {number(omega)}²) = {number(math.hypot(sigma, omega))} rad/s, the mode's "
        f"undamped-like frequency, and ζ = −σ/|λ| = {number(-sigma)}/{number(math.hypot(sigma, omega))} = "
        f"{number(100 * zeta)} %.",
        unit="%",
    )


def _halving(rng: np.random.Generator) -> Question:
    m2 = pick(rng, (1.5, 2.0, 3.0))
    c = pick(rng, (1.0, 2.0, 4.0))
    s = TwoMass(m2=m2, c=c)
    one = state_modes(*s.matrices())[0]
    sigma = round(one.sigma, 3)
    t = math.log(2.0) / -sigma
    return Question(
        f"Two masses, 1 kg and {number(m2)} kg, with dampers of {number(c)} N·s/m. Mode 1's eigenvalues are "
        f"λ = {number(sigma)} ± {number(one.omega, 4)}i /s. Started in that state-space mode alone, how long until "
        "its pair's size has halved?",
        t,
        f"Alone, a state-space mode's pair shrinks as e^(σt), whatever the other mode does: it halves when "
        f"e^(σt) = 1/2, t = ln 2/|σ| = 0.6931/{number(-sigma)} = {number(t)} s.",
        unit="s",
        setup=dict(m2=m2, c=c, basis=STATE, start=STATE_ONE, tab=TAB_SIZES),
    )


def _lag(rng: np.random.Generator) -> Question:
    c = pick(rng, (2.0, 5.0, 10.0))
    m2 = pick(rng, (1.5, 2.0, 3.0))
    one = state_modes(*TwoMass(m2=m2, c=c).matrices())[0]
    ratio = complex(one.shape[1] / one.shape[0])
    a, b = rounded(ratio.real), rounded(-ratio.imag)  # as printed
    lag = math.degrees(math.atan2(b, a))
    return Question(
        f"Two masses, 1 kg and {number(m2)} kg, with dampers of {number(c)} N·s/m beside the springs. Mode 1's shape, "
        f"scaled so m₁'s part is 1, is ψ = (1, {number(a)} − {number(b)}i). By how many degrees does m₂ lag m₁?",
        lag,
        f"Each mass moves as the real part of its ψ times e^(λt): m₂'s part, {number(a)} − {number(b)}i, sits "
        f"arctan({number(b)}/{number(a)}) = {number(lag)}° behind m₁'s 1, so m₂ reaches its peak that much later in "
        "each swing. A real shape would have no imaginary part, and no lag.",
        unit="°",
        tolerance=0.03,
        setup=dict(m2=m2, c=c, basis=STATE, start=STATE_ONE, tab=TAB_MATRICES),
    )


def _swings_to_halve(rng: np.random.Generator) -> Question:
    sigma = pick(rng, (-0.5, -1.0, -2.0))
    omega = pick(rng, (10.0, 15.0, 20.0, 30.0))
    t = math.log(2.0) / -sigma
    swings = t * omega / (2 * math.pi)
    return Question(
        f"A mode's eigenvalues are λ = {number(sigma)} ± {number(omega)}i /s. Started in it alone, how many swings "
        "does it make before its size has halved?",
        swings,
        f"Its size halves in t = ln 2/|σ| = 0.6931/{number(-sigma)} = {number(t)} s, and it swings at "
        f"ω/2π = {number(omega / (2 * math.pi))} Hz, so {number(t)} × {number(omega / (2 * math.pi))} = "
        f"{number(swings)} swings: the real part sets how fast it dies, the imaginary part how fast it turns.",
        tolerance=0.03,
    )


def _overdamped_zeta(rng: np.random.Generator) -> Question:
    fast = pick(rng, (-30.0, -40.0, -60.0))
    slow = pick(rng, (-5.0, -10.0, -15.0))
    wn = math.sqrt(fast * slow)
    zeta = -(fast + slow) / (2 * wn)
    return Question(
        f"Strong dampers have stopped a mode swinging: its two eigenvalues are real, λ<sub>a</sub> = {number(slow)} "
        f"and λ<sub>b</sub> = {number(fast)} /s. Read as one oscillator's pair, what is its damping ratio ζ?",
        zeta,
        f"A pair's product is ω<sub>n</sub>² and its sum −2ζω<sub>n</sub>, real or not: ω<sub>n</sub> = "
        f"√({number(slow)} × {number(fast)}) = {number(wn)} rad/s, and ζ = {number(-(fast + slow))}/(2 × {number(wn)}) "
        f"= {number(zeta)}. Over 1, as an overdamped mode's must be: it slides home without turning.",
        tolerance=0.03,
    )


UNCOUPLES = ("Yes: they uncouple the dampers too", "No: the dampers still couple them")


def _proportional(rng: np.random.Generator) -> Question:
    case = int(rng.integers(3))
    c = pick(rng, (1.0, 2.0, 5.0))
    if case == 0:
        setup: dict[str, object] = dict(m2=1.0)
        about, answer = "two 1 kg masses, 400 N/m to each wall", 0
        working = (
            "Equal masses and equal walls: symmetry sets all three matrices' directions at ±45°, so the modes of M and "
            "K make VᵀCV diagonal too, and T⁻¹AT in the modes of M and K has no coupling."
        )
    elif case == 1:
        setup = dict(m2=2.0)
        about, answer = "a 1 kg and a 2 kg mass, 400 N/m to each wall", 1
        working = (
            "Unequal masses turn the modes of M and K away from ±45°, but the dampers are still "
            "[[2, −1], [−1, 2]], no mix of M and K: the damping isn't proportional, and VᵀCV keeps a term off its diagonal, and the dampers couple the modes."
        )
    else:
        setup = dict(m2=1.0, k3=900.0)
        about, answer = "two 1 kg masses, 400 N/m to one wall and 900 N/m to the other", 1
        working = (
            "Unequal walls turn the modes of M and K, and the dampers, [[2, −1], [−1, 2]], don't follow: "
            "the damping isn't proportional, and VᵀCV isn't diagonal in them."
        )
    return Question(
        f"Dampers of {number(c)} N·s/m sit beside each of the three springs of {about}, 100 N/m between them. Do the "
        "modes of M and K uncouple the equations, dampers and all?",
        answer,
        working,
        choices=UNCOUPLES,
        why=(
            ""
            if answer == 0
            else "Only proportional damping (C = αM + βK, say, or a symmetry that fixes all three matrices' "
            "directions) is uncoupled by the modes of M and K. Is this?",
            ""
            if answer == 1
            else "Here the damping is proportional: the symmetry that fixes the modes fixes C's directions too.",
        ),
        setup=setup | dict(c=c, basis=UNDAMPED, start=UNDAMPED_TWO, tab=TAB_MATRICES),
    )


PROBLEMS = tuple(
    Problem(key, title, "state_page", f"See {page_link('state_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("damping-ratio", "A mode's damping ratio", "eigen", "A's modes come in pairs", _damping_ratio),
        ("halving", "A spiral halving", "real-basis", "A real basis: one plane a mode", _halving),
        ("proportional", "Do the modes of M and K do?", "compare", "Three bases compared", _proportional),
        ("lag", "A complex shape's lag", "complex-shapes", "Complex shapes", _lag),
        ("swings-to-halve", "Swings before halving", "real-basis", "A real basis: one plane a mode", _swings_to_halve),
        ("overdamped-zeta", "An overdamped pair", "overdamped", "An overdamped mode", _overdamped_zeta),
    )
)

TIPS = {
    "m1": "<p>The left mass. Drag the ring on it up for a heavier one as it runs.</p>",
    "m2": "<p>The right mass. At 2 kg, the page's start, the damping isn't proportional: the modes of M "
    "and K can't uncouple them.</p>",
    "k1": "<p>The spring from the left wall to m₁.</p>",
    "k2": "<p>The coupling spring between the masses.</p>",
    "k3": "<p>The spring from m₂ to the right wall.</p>",
    "c": "<p>A viscous damper beside each of the three springs, each this strong. Past about 19 N·s/m (with m₂ = "
    "2 kg) mode 2 is overdamped.</p>",
    "basis": "<p>Which coordinates the two planes show the four numbers of the state in, a pair a plane: each mass's "
    "displacement and velocity; each mode of M and K's; A's own modes, which uncouple any dampers; or your own: a "
    "shape for each mode you drag on the Matrices tab, to find A's by feel. Switch it as it runs: the motion "
    "doesn't change, only its description.</p>",
    "written": "<p>How the Matrices tab writes the basis. Real: T, each mode's pair as two real columns, Re y and Im "
    "y of its state vector y = [ψ; λψ], so its coordinates w are real, the planes' own, and A's modes make T⁻¹AT 2×2 "
    "blocks of σ and ω. Complex: Y, each pair as y and its conjugate ȳ, as an eigensolver gives A's modes, so its "
    "coordinates p come in conjugates, p = (w₁ − iw₂)/2, and A's modes make Y⁻¹AY diagonal, λ and λ̄. The same "
    "basis either way.</p>",
    "start": "<p>Start the masses from here and let them go: in one of the last page's modes (the modes of M and K), "
    "displaced along its shape and let go from rest; or in one of A's own modes, displaced along Re ψ and already "
    "moving as the damped mode moves. Under the buttons: the last start's x and ẋ, and where it puts each pair on "
    "the planes. To pull one mass alone, drag it.</p>",
}

NOTES_HTML = load_notes("state_space", figures=state_space_figures.FIGURES, trials=trials_html(TRIALS))
