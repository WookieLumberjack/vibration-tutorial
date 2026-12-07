"""Deriving the equations' Things to try, practice problems, tips and notes, without Qt (#478 Phase 4, page
standard item 7).

Its state is `view_models/deriving.py`'s `DerivingTrial`; `gui/deriving.py` binds the page's controls to it and
runs the system it picks live. A trial is a setup to go back to: it sets the system, pulls it to `pull1`, `pull2`
(the block's x and the disc's s in mm, or the rods' angles in degrees) and lets go, and says what to look for. Its
prediction is asked only once the reader has handled the system (`lesson.TrialBox(ask_after_play=True)`), about a
case they haven't tried.

Working on it: `tests/numbers/test_numbers_deriving.py` checks the trials' numbers, `tests/test_practice.py` the problems,
`tests/test_qt_free.py` that this loads no Qt.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.disc_block import SPIN, DiscBlock, Shape, pull
from ..core.double_pendulum import DoublePendulum, matrices, modes
from ..core.practice import Prediction, Problem, Question, number, pick, rounded
from ..view_models.deriving import DISC, PENDULUM, TAB_ENERGY, TAB_EQUATIONS, TAB_TWO_WAYS, DerivingTrial
from ..view_models.text import number as sig
from . import deriving_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TWO_PI = 2.0 * math.pi
P = "deriving_page"

TRIALS = (
    DerivingTrial(
        "Pull the block and let go",
        "The block pulled 20 mm from rest and let go. The disc stays behind at first, rolling back along the block "
        "as the block leaves, and the two trade the motion. The floor's friction, <m>μN</m> = 0.589 N, takes "
        "<m>2μN/k<sub>1</sub></m> = 2.94 mm off each half swing of the block alone; here the disc's pull on the "
        "post joins in, and the block soon sticks, while the disc rocks on it. Watch the free-body diagrams: the "
        "contact force <m>F<sub>t</sub></m> is in both, equal and opposite, and the Two ways tab plots it.",
        pull1=20.0,
        tab=TAB_TWO_WAYS,
    ),
    DerivingTrial(
        "No friction",
        "The same pull with the floor oiled, <m>μ</m> = 0. Pulled with the disc at rest on it, the block's swing "
        "is two modes in equal parts, 10 mm each, at 1.52 and 2.53 Hz. They fall in and out of step about once a "
        "second (2.53 − 1.52 = 1.01 Hz): in step the block swings 20 mm, out of step it all but stops while the "
        "disc rolls to and fro on it, then it takes the motion back. Each alone would swing at 1.84 Hz: coupled, "
        "they split.",
        friction=0.0,
        pull1=20.0,
        tab=TAB_EQUATIONS,
        predict=Prediction(
            "The block pulled 20 mm and let go, the disc at rest on it, no friction anywhere. Over the next few "
            "seconds, the block…",
            ("swings steadily, dying slowly", "swings in bursts, all but stopping between them", "stops at once"),
            1,
            why=(
                "It would if it were alone. But each pull on the axle's spring sets the disc rolling, and the disc "
                "takes the motion: the block's two modes beat.",
                "",
                "Nothing holds it: with no friction it can only hand its motion to the disc and take it back.",
            ),
        ),
    ),
    DerivingTrial(
        "A ring instead of the disc",
        "The disc swapped for a ring of the same mass, its mass all at the rim: <m>J = m<sub>2</sub>r²</m>, not "
        "<m>½m<sub>2</sub>r²</m>, so <m>J/r²</m> = 1 kg. The disc's travel <m>s</m> now carries <m>m<sub>2</sub> + J/r²</m> = 2 kg, not "
        "1.5 kg, and both frequencies fall, to 1.42 and 2.25 Hz. Try a block that slides without turning (no "
        "spin): 1.59 and 3.18 Hz.",
        shape=Shape.RING,
        friction=0.0,
        pull1=20.0,
        predict=Prediction(
            "The disc swapped for a ring of the same mass and size. Its frequencies…",
            ("fall", "stay the same", "rise"),
            0,
            ordered=True,
            why=(
                "",
                "The same mass, but spread out to the rim: twice the spin inertia, J = m₂r². Every roll now spins up "
                "more inertia, and the frequencies fall.",
                "A ring spins harder than a disc: twice the inertia J = m₂r², more to drive, so slower.",
            ),
        ),
    ),
    DerivingTrial(
        "A disc twice as wide",
        "The disc twice as wide, 0.2 m, its mass the same. <m>J = ½m<sub>2</sub>r²</m> is four times as big, but it "
        "turns <m>θ = s/r</m>, half as far for each meter it rolls: <m>½Jθ̇² = ½(J/r²)ṡ²</m>, and <m>J/r²</m> = "
        "<m>½m<sub>2</sub></m> whatever <m>r</m> is. The frequencies don't move, 1.52 and 2.53 Hz; only the mark on it turns "
        "slower. Drag the ring on its rim as it rolls: nothing changes but the turning.",
        radius=0.2,
        friction=0.0,
        pull1=20.0,
        predict=Prediction(
            "The disc made twice as wide, its mass the same. Its frequencies…",
            ("fall", "stay the same", "rise"),
            1,
            ordered=True,
            why=(
                "J = ½m₂r² is four times bigger, but the disc turns half as far for each meter it rolls: J/r² is "
                "the same, and so is the motion.",
                "",
                "Nothing about it is stiffer or lighter: J/r² = ½m₂ whatever the size, and the motion is the same.",
            ),
        ),
    ),
    DerivingTrial(
        "The floor holds the block",
        "A grippy floor, <m>μ</m> = 0.3, so the floor can hold the block with up to <m>μN</m> = 8.83 N, and the "
        "disc pulled 30 mm along it. Rolling, the disc pulls on the post and pushes back along the top, at most "
        "<m>m<sub>2</sub>s̈ = m<sub>2</sub>k<sub>2</sub>s/(m<sub>2</sub> + J/r²)</m> = 4 N between them: the block never moves. With one coordinate "
        "held the disc swings alone, at <m>√(k<sub>2</sub>/(m<sub>2</sub> + J/r²))</m>, 1.84 Hz, and each free-body "
        "diagram's forces still add up: the floor's friction is whatever holds the block.",
        friction=0.3,
        pull2=30.0,
    ),
    DerivingTrial(
        "The disc breaks it loose",
        "A smoother floor, <m>μ</m> = 0.1, holding the block with at most 2.94 N, and the disc pulled 30 mm: "
        "rolling back it pushes 4 N, and the block breaks free at once. Through the disc's first swings the block "
        "lurches, sticks and breaks free again; each slide takes energy out as heat, and within a second the "
        "floor holds it for good while the disc rolls on. The floor's friction does work only while the block "
        "slides: the Energy tab books its heat apart from the dampers'.",
        friction=0.1,
        pull2=30.0,
        tab=TAB_ENERGY,
    ),
    DerivingTrial(
        "A double pendulum in its slower mode",
        "The double pendulum, two 1 kg bobs on 0.5 m rods, let go with the upper rod at 10° and the lower at "
        "14.1°, √2 times as far: the slower mode's shape. It swings in that shape at 0.540 Hz, both rods together, "
        "and its linear ghost keeps with it. Here <m>M</m> couples the angles and <m>K</m> doesn't: the disc's "
        "kind of coupling, through the inertia.",
        system=PENDULUM,
        pull1=10.0,
        pull2=14.1,
        tab=TAB_EQUATIONS,
    ),
    DerivingTrial(
        "Let go from 120° and 150°",
        "Let go from high up. The whole equations are nonlinear, and the linear ghost is soon nowhere near. "
        "The faint twin started a millionth of a radian further over: at first they swing as one, but the gap "
        "between them doubles about every third of a second, and within ten seconds nothing about one tells you where "
        "the other is. That's chaos: deterministic, and unpredictable all the same.",
        system=PENDULUM,
        pull1=120.0,
        pull2=150.0,
        tab=TAB_TWO_WAYS,
        predict=Prediction(
            "A twin pendulum let go from the same place, its lower rod a millionth of a radian further over. Ten "
            "seconds later, the two…",
            ("still swing as one", "differ by about a thousandth of a radian", "swing wholly differently"),
            2,
            ordered=True,
            why=(
                "A small swing would: its difference stays small. From this high the motion is chaotic, and the "
                "difference doubles about every third of a second.",
                "Thirty doublings in ten seconds make a millionth a whole radian and more.",
                "",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice


def _rolling_mass(rng: np.random.Generator) -> Question:
    m = pick(rng, (0.5, 1, 2, 4))
    shape = Shape.DISC if rng.integers(2) else Shape.RING
    beta = SPIN[shape]
    entry = m * (1 + beta)
    kind = "a uniform disc" if shape is Shape.DISC else "a thin ring"
    return Question(
        f"{kind.capitalize()} of mass {sig(m)} kg rolls without slipping on top of a block, its travel along the block "
        "s. In the block's x and s, what is M₂₂, the mass matrix's entry for s?",
        entry,
        f"T = ½m₁ẋ² + ½m₂(ẋ + ṡ)² + ½Jθ̇² with θ̇ = ṡ/r, so M₂₂ = m₂ + J/r². For {kind} J = "
        f"{'½' if beta == 0.5 else ''}m₂r², J/r² = {number(beta * m)} kg: M₂₂ = {number(entry)} kg, whatever r is.",
        unit="kg",
        setup=dict(disc=m, shape=shape, tab=TAB_EQUATIONS),
    )


def _disc_alone(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (0.5, 1, 2)), pick(rng, (100, 200, 400, 800))
    shape = Shape.DISC if rng.integers(2) else Shape.RING
    p = DiscBlock(disc=m, k2=k, shape=shape)
    f = p.separate_frequencies()[1]
    return Question(
        f"A {sig(m)} kg {'disc' if shape is Shape.DISC else 'ring'} rolls on a block the floor holds still, its "
        f"axle tied to a post on the block by a {sig(k)} N/m spring. At what frequency does it roll to and fro?",
        f,
        f"With x held, the second row is (m₂ + J/r²)s̈ + k₂s = 0: m₂ + J/r² = {number(m + p.spin)} kg, so "
        f"ω = √({sig(k)}/{number(m + p.spin)}) = {number(TWO_PI * f)} rad/s, f = {number(f)} Hz.",
        unit="Hz",
        setup=dict(disc=m, k2=k, shape=shape, friction=0.5, pull2=20.0),
    )


def _holds(rng: np.random.Generator) -> Question:
    M, m = pick(rng, (1, 2, 4)), pick(rng, (0.5, 1, 2))
    mu, k = pick(rng, (0.05, 0.1, 0.2, 0.3)), pick(rng, (200, 400, 800))
    p = DiscBlock(block=M, disc=m, k1=k, friction=mu)
    reach = rounded(p.sliding / k)
    return Question(
        f"A {sig(M)} kg block carries a {sig(m)} kg disc at rest on it, on a floor with μ = {sig(mu)}, tied to the wall "
        f"by a {sig(k)} N/m spring. How far from where the spring is slack can it be let go and stay put (mm)?",
        1000 * reach,
        f"The floor pushes up N = (m₁ + m₂)g = {number(p.normal)} N and holds with up to μN = {number(p.sliding)} N. "
        f"The spring pulls k₁x: it stays while k₁x ≤ μN, x ≤ {number(p.sliding)}/{sig(k)} = {number(1000 * reach)} mm.",
        unit="mm",
        setup=dict(block=M, disc=m, k1=k, friction=mu, pull1=1000 * reach * 0.95),
    )


def _contact(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (0.5, 1, 2)), pick(rng, (100, 200, 400))
    s = pick(rng, (10, 20, 30))
    p = DiscBlock(disc=m, k2=k, friction=0.5)
    z = np.array([0.0, s / 1000, 0.0, 0.0])
    s_ddot = -k * s / 1000 / (m + p.spin)
    fc = -p.spin * s_ddot
    assert abs(pull(p, z) - m * s_ddot) < 1e-9
    return Question(
        f"A uniform {sig(m)} kg disc on a block the floor holds still, pulled {sig(s)} mm along it against a "
        f"{sig(k)} N/m axle spring and let go. How hard does the block's top push it along at that instant (N)?",
        abs(fc),
        f"The disc's spin: Jθ̈ = −F<sub>t</sub>r with θ̈ = s̈/r, so F<sub>t</sub> = −(J/r²)s̈. Its travel: "
        f"(m₂ + J/r²)s̈ = −k₂s, s̈ = −{sig(k)} × {number(s / 1000)}/{number(m + p.spin)} = {number(s_ddot)} m/s². "
        f"So |F<sub>t</sub>| = {number(p.spin)} × {number(-s_ddot)} = {number(abs(fc))} N, forward.",
        unit="N",
        setup=dict(disc=m, k2=k, friction=0.5, pull2=s, tab=TAB_TWO_WAYS),
    )


def _no_constraints(rng: np.random.Generator) -> Question:
    return Question(
        "Writing the disc on the block's equations by Lagrange in x and s, which of these forces must you work "
        "out along the way?",
        0,
        "None of them. The contact force at the disc's foot does no work (rolling, the foot doesn't slide), and "
        "the floor's push up and the weights do none either (nothing moves up or down): only the friction under "
        "the block, which does, comes in, as the generalized force Q = (F, 0).",
        choices=(
            "None of them",
            "The contact force at the disc's foot",
            "The floor's push up on the block",
            "Both of those",
        ),
        why=(
            "",
            "The free-body diagrams need it, as an unknown to eliminate. Lagrange doesn't: it does no work, since "
            "the disc's foot doesn't slide on the block.",
            "It does no work, since the block doesn't move up or down, so it never appears (it does set the friction "
            "μN, but that's the floor's friction, not N, coming in).",
            "Neither does any work in a motion the coordinates allow, so neither appears.",
        ),
    )


def _equal_frequency(rng: np.random.Generator) -> Question:
    m, L = pick(rng, (0.5, 1, 2)), pick(rng, (0.25, 0.5, 1))
    slow = modes(DoublePendulum(m, m, L, L))[0].frequency
    return Question(
        f"A double pendulum has two {sig(m)} kg bobs on light rods {sig(L)} m long. At what frequency is its slower "
        "small-swing mode?",
        slow,
        f"M = mL²[[2, 1], [1, 1]] and K = mgL diag(2, 1), so det(K − ω²M) = 0 gives ω² = (2 ∓ √2)g/L. The slower: "
        f"ω = √({number(2 - math.sqrt(2))} × 9.81/{sig(L)}) = {number(TWO_PI * slow)} rad/s, f = {number(slow)} Hz.",
        unit="Hz",
        setup=dict(system=PENDULUM, upper=m, lower=m, upper_length=L, lower_length=L),
    )


def _cross_mass(rng: np.random.Generator) -> Question:
    m2, a, b = pick(rng, (0.5, 1, 2, 3)), pick(rng, (0.3, 0.5, 0.8)), pick(rng, (0.2, 0.4, 0.6))
    p = DoublePendulum(1.0, m2, a, b)
    entry = float(matrices(p).M[0, 1])
    return Question(
        f"A double pendulum's lower bob is {sig(m2)} kg, its rods {sig(a)} m (upper) and {sig(b)} m (lower). In the "
        "rods' angles from the vertical, what is M₁₂, the mass matrix's coupling term?",
        entry,
        f"T's cross term is m<sub>2</sub>L<sub>1</sub>L<sub>2</sub> cos(θ<sub>1</sub> − θ<sub>2</sub>) θ̇<sub>1</sub>"
        f"θ̇<sub>2</sub>, cos → 1 at rest: M₁₂ = {sig(m2)} × {sig(a)} × {sig(b)} = {number(entry)} kg·m².",
        unit="kg·m²",
        setup=dict(system=PENDULUM, lower=m2, upper_length=a, lower_length=b, tab=TAB_EQUATIONS),
    )


def _twins(rng: np.random.Generator) -> Question:
    return Question(
        "Two double pendulums are let go at 120° and 150°, the second's lower rod a millionth of a radian further "
        "over. Ten seconds later, how do their motions compare?",
        0,
        "They're wholly different: from that high the motion is chaotic, and the difference doubles about every "
        "third of a second, past a radian within ten seconds.",
        choices=(
            "Wholly different",
            "Still a millionth of a radian apart",
            "About a thousandth of a radian apart",
            "Identical: the equations are deterministic",
        ),
        why=(
            "",
            "That's how a linear system behaves, a small difference staying small. From 120° the motion is "
            "chaotic: the difference doubles about every third of a second.",
            "Doubling every third of a second for ten seconds is about thirty doublings, a billion times over: "
            "past a radian.",
            "Deterministic, yes, but the starts differ by a millionth of a radian, and chaos makes that grow "
            "exponentially.",
        ),
        setup=dict(system=PENDULUM, pull1=120.0, pull2=150.0, tab=TAB_TWO_WAYS),
        predict=True,
    )


PROBLEMS = tuple(
    Problem(key, title, P, f"See {page_link(P, anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("rolling-mass", "M₂₂ of a rolling disc", "disc-block", "A disc rolling on a sliding block", _rolling_mass),
        ("disc-alone", "The disc on a held block", "disc-block", "A disc rolling on a sliding block", _disc_alone),
        ("block-holds", "When the floor holds the block", "friction", "Friction under the block", _holds),
        ("contact-force", "The contact force", "free-body", "Free-body diagrams", _contact),
        ("no-constraints", "What Lagrange leaves out", "lagrange", "Lagrange's equations", _no_constraints),
        (
            "pendulum-frequency",
            "A double pendulum's slower mode",
            "double-pendulum",
            "A double pendulum",
            _equal_frequency,
        ),
        ("pendulum-mass", "M₁₂ of a double pendulum", "double-pendulum", "A double pendulum", _cross_mass),
        ("pendulum-twins", "Predict: two releases from high up", "double-pendulum", "A double pendulum", _twins),
    )
)

TIPS = {
    "system": "<p>The disc rolling on a sliding block: translation and rotation joined by rolling, with friction "
    "under the block. The double pendulum: two pendulums, one hung from the other, whose whole equations are "
    "nonlinear. Switched as it runs, the other system starts at rest.</p>",
    "block": "<p>m₁: the block that slides on the floor. Changed as it runs, the momenta are kept (∂T/∂q̇).</p>",
    "disc": "<p>m₂: the disc's mass. Its spin J/r² = βm₂ goes with it.</p>",
    "radius": "<p>r: the disc's radius. It sets how far the disc turns, θ = s/r, and nothing else: J/r² is the "
    "same whatever r is.</p>",
    "shape": "<p>How the rolling body's mass is spread: a disc (J = ½m₂r²), a ring (J = m₂r²), or a block that "
    "slides on a frictionless top without turning (J = 0).</p>",
    "k1": "<p>k₁: the spring from the wall to the block.</p>",
    "c1": "<p>c₁: the damper beside it.</p>",
    "k2": "<p>k₂: the spring from a post on the block to the disc's axle.</p>",
    "c2": "<p>c₂: the damper beside it.</p>",
    "friction": "<p>μ: the friction coefficient between the block and the floor. The floor pushes up N = (m₁ + m₂)g, "
    "so it holds the block still with up to μN, and slows it with μN while it slides. 0: the floor oiled, and the "
    "motion is linear.</p>",
    "coordinates": "<p>Which coordinates the Equations tab derives in: the block's x and the disc's travel on it "
    "s, or each from its rest, x and the disc's center X = x + s. The motion is the same.</p>",
    "upper": "<p>m₁: the upper bob.</p>",
    "lower": "<p>m₂: the lower bob, hung from the upper.</p>",
    "upper_length": "<p>L₁: the upper rod, from the pivot.</p>",
    "lower_length": "<p>L₂: the lower rod, from the upper bob.</p>",
    "damping": "<p>c: a damper at each joint, at the pivot on θ̇₁ and at the elbow on the bend's rate.</p>",
    "gravity": "<p>g: gravity is both rods' spring.</p>",
    "angles": "<p>Which coordinates the Equations tab derives in: each rod's angle from the vertical, or the upper's "
    "and the elbow's bend φ = θ₂ − θ₁.</p>",
}

NOTES_HTML = load_notes("deriving", figures=deriving_figures.FIGURES, trials=trials_html(TRIALS))

__all__ = ["DISC", "NOTES_HTML", "PENDULUM", "PROBLEMS", "TAB_ENERGY", "TAB_EQUATIONS", "TIPS", "TRIALS"]
