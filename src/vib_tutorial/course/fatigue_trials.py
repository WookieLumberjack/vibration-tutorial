"""The Fatigue page's Things to try, practice problems, tips and notes (no Qt).

Its trials and problems share the page's state, `view_models/fatigue.FatigueState`: a trial sets the shaking, the
bracket and the detail and starts the run; a problem's setup does the same at rest. The numbers each trial's note
quotes are the spectral ones (`view_models/live_fatigue.spectral`), which the run's count settles toward;
`tests/test_fatigue_view.py` checks them.

Working on it: `tests/test_practice.py` checks every problem over 50 seeds; `tests/numbers/test_numbers_fatigue.py`
the notes' numbers.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.fatigue import Curve, rainflow
from ..core.practice import Prediction, Problem, Question, at_least, at_most, kept, number, pick, rounded
from ..view_models.fatigue import (
    HOUR,
    TAB_DAMAGE,
    TAB_RAINFLOW,
    TAB_RANGES,
    FatigueState,
    bracket,
    curve,
    shaking,
)
from ..view_models.live_fatigue import spectral
from ..view_models.text import number as sig
from . import fatigue_figures
from .links import load_notes, page_link
from .trials_text import trials_html

OPENING = FatigueState("", "")


def dirlik_hours(s: FatigueState) -> float:
    """Dirlik's life (hours) of the bracket `s` sets up."""
    return 1.0 / spectral(bracket(s), shaking(s), curve(s)).dirlik / HOUR


TRIALS = (
    FatigueState(
        "A bracket on a shaken base",
        "A 2 kg bracket on a stiff root carries a 1 kg payload on a soft mount, its base shaken by 0.02 g²/Hz from "
        "10 to 250 Hz. <then>The stress at its root, 30.4 MPa RMS, has two peaks, the payload's mode at 30.1 Hz and the "
        "bracket's at 75.4 Hz. Rainflow counts its cycles as it runs and Miner's rule adds up their damage: the "
        "Damage tab's line grows toward Dirlik's estimate, a life of 6.01 hours, and under the narrow band's, "
        "5.36 hours.",
        speed=5.0,
    ),
    FatigueState(
        "Rainflow, a cycle at a time",
        "Slowed to a fiftieth. Each reversal of the stress is read onto a stack; when the newest range is at least "
        "the one before it, the stress has gone over that one and back, and it's counted, a full cycle, and taken "
        "off. <then>A small ripple on a big swing closes a small cycle and leaves the swing to be counted whole.",
        tab=TAB_RAINFLOW,
        speed=0.02,
    ),
    FatigueState(
        "The ranges",
        "The counted ranges' density builds <then>toward Dirlik's, an exponential for the small cycles the fast mode "
        "rides on the slow one and Rayleigh humps for the rest, not toward Rayleigh's single hump, the narrow "
        "band's. Weighted by the damage each does, <m>S<sup>3</sup></m>, it is the large ranges, well above the "
        "RMS, that count.",
        tab=TAB_RANGES,
        speed=5.0,
    ),
    FatigueState(
        "A heavier payload",
        "Twice the payload, 2 kg: its mode falls, and the two peaks part further (<m>α<sub>i</sub></m> = 0.68, "
        "from 0.81). The narrow-band formula counts every up-crossing as a cycle of the whole stress's Rayleigh, "
        "and now overestimates the damage by 24 %: a life of 4.46 hours against Dirlik's 5.55.",
        payload=2.0,
        speed=5.0,
        predict=Prediction(
            "The payload doubled to 2 kg, its mode further below the bracket's. Against the count, the "
            "narrow-band formula's damage comes out…",
            ("Too low", "About right", "Too high"),
            2,
            ordered=True,
            why=(
                "It errs the other way: counting every crossing as a cycle of the whole stress overcounts.",
                "With two peaks far apart the stress isn't a narrow band: many crossings are small ripples, which "
                "the formula counts as large cycles. It comes out 24 % high.",
                "",
            ),
        ),
    ),
    FatigueState(
        "A stiff mount",
        "The payload's mount 100 times stiffer, 4000 kN/m: the payload rides with the bracket, so the root carries "
        "it all at the bracket's own mode, and the stress has one peak (<m>α<sub>i</sub></m> = 0.95), 49.8 MPa "
        "RMS. The narrow-band formula and Dirlik's agree within 1.2 %, and the life falls to 1.34 hours: the soft "
        "mount was isolating the payload.",
        k_mount=4000.0,
        speed=5.0,
        predict=Prediction(
            "The payload's mount made 100 times stiffer. The bracket's fatigue life…",
            ("Gets longer", "Stays about the same", "Gets shorter"),
            2,
            ordered=True,
            why=(
                "A stiff mount doesn't stiffen the root: it ties the payload to the bracket, so its inertia loads "
                "the root at the bracket's resonance.",
                "The soft mount was isolating the payload: its mode sat below the bracket's. Stiff, the payload "
                "loads the root at the bracket's resonance.",
                "",
            ),
        ),
    ),
    FatigueState(
        "Twice the RMS",
        "The shaking's PSD four times as high, 0.08 g²/Hz, so every stress twice as large. On a slope of 3 each "
        "cycle does <m>2<sup>3</sup></m> = 8 times the damage: the life falls from 6.01 hours to 45 minutes. A "
        "load 10 % high costs a quarter of the life (<m>1/1.1<sup>3</sup></m> = 0.75): the load must be right "
        "before anything else is.",
        level=0.08,
        speed=5.0,
        predict=Prediction(
            "The shaking's PSD made four times as high, on an S–N slope of 3. How much faster does the damage grow?",
            ("Twice", "Four times", "Eight times", "Sixty-four times"),
            2,
            ordered=True,
            why=(
                "The PSD four times as high makes the stress twice as large, and the damage goes as S³.",
                "That's the PSD's factor. The stress is twice as large, and the damage goes as S³: 8 times.",
                "",
                "That's the PSD's factor cubed. The stress (its square root) is twice as large: 2³ = 8 times.",
            ),
        ),
    ),
    FatigueState(
        "A steeper S–N curve",
        "A slope of 5, closer to a machined part than a weld. Each cycle's damage goes as <m>S<sup>5</sup></m>, so "
        "the Ranges tab's damage weighting moves to the largest, rarest ranges, and the life falls to 2.15 hours "
        "(the curve still through 80 MPa at two million cycles). The narrow-band formula is now 16 % high.",
        b=5.0,
        tab=TAB_RANGES,
        speed=5.0,
        predict=Prediction(
            "The S–N slope made 5. Which of the stress's cycles do most of the damage?",
            ("The many small ones", "The ones near the RMS", "The few largest"),
            2,
            why=(
                "Small cycles are many, but each does damage as S⁵: half the range does 1/32 of the damage.",
                "The damage per cycle grows as S⁵, so it's weighted hard toward the largest, rarest ranges, far "
                "above the RMS.",
                "",
            ),
        ),
    ),
    FatigueState(
        "More damping",
        "Each spring's damping from 2 % to 5 %. The resonant peaks fall as <m>1/√ζ</m> in RMS (Miles), so the "
        "stress falls to 19.2 MPa RMS, and the damage, as its cube, by about <m>2.5<sup>1.5</sup></m>: the life "
        "rises from 6.01 hours to 24.2, four times.",
        zeta=5.0,
        speed=5.0,
        predict=Prediction(
            "The damping raised from 2 % to 5 % (2.5 times). The bracket's life grows about…",
            ("2.5 times", "4 times", "16 times"),
            1,
            ordered=True,
            why=(
                "The RMS stress falls as 1/√ζ, and the damage as its cube: 2.5<sup>1.5</sup> ≈ 4 times.",
                "",
                "The damage goes as the stress cubed, and the stress only as 1/√ζ: 2.5<sup>1.5</sup> ≈ 4 times.",
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
DAY = 86400.0


def _basquin(rng: np.random.Generator) -> Question:
    s_ref, b = pick(rng, (50, 80, 100, 125)), pick(rng, (3, 4, 5))
    S = pick(rng, (0.5, 0.8, 1.5, 2)) * s_ref
    N = float(Curve(b, s_ref).cycles(S)) / 1e6
    return Question(
        f"A detail survives two million cycles of a {sig(s_ref, 6)} MPa range, on an S–N slope of {sig(b, 6)}. How "
        f"many million cycles of a {sig(S, 6)} MPa range does it survive?",
        N,
        f"N = N<sub>ref</sub>(S/S<sub>ref</sub>)<sup>−b</sup> = 2 million × ({sig(S, 6)}/{sig(s_ref, 6)})"
        f"<sup>−{sig(b, 6)}</sup> = {number(N)} million cycles.",
        unit="million cycles",
        setup=dict(b=b, s_ref=s_ref, tab=TAB_DAMAGE),
    )


def _miner(rng: np.random.Generator) -> Question:
    c = Curve()
    ranges = (pick(rng, (40, 60)), pick(rng, (80, 100)), pick(rng, (120, 160)))
    counts = (pick(rng, (1, 2, 5)) * 1e6, pick(rng, (1, 2, 5)) * 1e5, pick(rng, (1, 2, 5)) * 1e4)
    lives = [float(c.cycles(S)) for S in ranges]
    D = sum(n / N for n, N in zip(counts, lives, strict=True))
    blocks = ", ".join(
        f"{sig(n / 1e6, 6)} million cycles of {sig(S, 6)} MPa" for S, n in zip(ranges, counts, strict=True)
    )
    terms = " + ".join(f"{sig(n / 1e6, 6)}/{number(N / 1e6)}" for n, N in zip(counts, lives, strict=True))
    return Question(
        f"A welded detail (slope 3, 80 MPa range at two million cycles) takes {blocks}. What is its Miner's sum?",
        D,
        f"Each range's life is N = 2 million × (80/S)³; D = Σ n/N, in millions of cycles: {terms} = {number(D)}"
        + (": past 1, it has failed." if D > 1 else "."),
    )


def _narrow_life(rng: np.random.Generator) -> Question:
    nu0, sigma = pick(rng, (1, 2, 5, 10)), pick(rng, (10, 15, 20, 30))
    c = Curve()
    rate = nu0 * (2 * math.sqrt(2) * sigma) ** 3 * math.gamma(2.5) / c.K
    return Question(
        f"A narrow-band stress at {sig(nu0, 6)} Hz, {sig(sigma, 6)} MPa RMS, on a welded detail (slope 3, 80 MPa "
        "range at two million cycles). By the narrow-band formula, how many days does it last?",
        1 / rate / DAY,
        f"Each up-crossing is a cycle, its amplitude Rayleigh: the damage a second is ν₀(2√2σ)<sup>b</sup>Γ(1 + b/2)/K "
        f"= {sig(nu0, 6)} × {number((2 * math.sqrt(2) * sigma) ** 3)} × {number(math.gamma(2.5))}/{number(c.K)} = "
        f"{number(rate)}, so the life is {number(1 / rate)} s, {number(1 / rate / DAY)} days.",
        unit="days",
        setup=dict(tab=TAB_DAMAGE),
    )


def _rainflow(rng: np.random.Generator) -> Question:
    top = pick(rng, (80, 100, 120))
    low, high = pick(rng, (20, 30, 40)), pick(rng, (60, 70))
    bottom = pick(rng, (-40, -20, 0))
    x = np.array([0.0, top, low, high, bottom])
    fall = f"{sig(bottom, 6)}".replace("-", "−")
    ranges, counts = rainflow(x)
    full = float(ranges[counts == 1.0][0])
    halves = sorted(float(r) for r in ranges[counts == 0.5])
    return Question(
        f"Rainflow-count the stress history 0, {sig(top, 6)}, {sig(low, 6)}, {sig(high, 6)}, {fall} MPa. What range "
        "has the one full cycle it finds?",
        full,
        f"The ripple {sig(low, 6)} → {sig(high, 6)} is no larger than the swing before it, and the fall to {fall} goes "
        f"past it: it closes a full cycle of {number(full)} MPa and is taken out. What's left, 0, {sig(top, 6)}, "
        f"{fall}, is two half cycles, {' and '.join(number(h) for h in halves)} MPa: the big swing still counted "
        "whole.",
        unit="MPa",
        setup=dict(tab=TAB_RAINFLOW, speed=0.02),
    )


def _overload(rng: np.random.Generator) -> Question:
    high, b = pick(rng, (5, 10, 15, 20)), pick(rng, (3, 4, 5))
    share = 100 / (1 + high / 100) ** b
    return Question(
        f"The stress on a part turns out {sig(high, 6)} % higher than designed for, its S–N slope {sig(b, 6)}. What "
        "percentage of the life it was designed for does it have?",
        share,
        f"The damage goes as S<sup>b</sup>, so the life as S<sup>−b</sup>: 1/{number(1 + high / 100)}"
        f"<sup>{sig(b, 6)}</sup> = {number(share)} %.",
        unit="%",
        tolerance=0.01,
    )


def _second_mode(rng: np.random.Generator) -> Question:
    return Question(
        "A narrow-band stress gains a second mode well apart from the first. Against a rainflow count, the "
        "narrow-band formula's damage comes out…",
        0,
        "…too high: it counts every up-crossing as a cycle of the whole σ's Rayleigh, but many of the crossings are "
        "small ripples of one mode riding on the other's swing.",
        choices=("Too high", "About right", "Too low"),
        why=(
            "",
            "The narrow-band formula counts every up-crossing as a cycle of the whole σ, but many are small "
            "ripples on the slow swing: it counts too much.",
            "It errs the other way: counting every crossing as a large cycle overcounts the damage.",
        ),
        setup=dict(payload=2.0, tab=TAB_DAMAGE),
        predict=True,
    )


def _steep_slope(rng: np.random.Generator) -> Question:
    return Question(
        "On a steep S–N curve (slope 5 or more), which of a random stress's cycles do most of the damage?",
        0,
        "The few largest: each cycle's damage goes as S⁵, so a range twice as large does 32 times the damage (the "
        "Ranges tab's damage weighting).",
        choices=("The few largest", "The many small ones", "The ones near the RMS, evenly"),
        why=(
            "",
            "Small cycles are many, but each does damage as S<sup>5</sup>: half the range does 1/32 of the damage.",
            "The damage per cycle grows as S<sup>5</sup>, so it's weighted hard toward the largest, rarest ranges, "
            "far above the RMS.",
        ),
        setup=dict(b=5.0, tab=TAB_RANGES),
        predict=True,
    )


def _short_record(rng: np.random.Generator) -> Question:
    return Question(
        "Only 20 s of the stress is counted, on a slope of 5. What does its rainflow damage do, from one 20 s "
        "stretch to the next?",
        0,
        "It scatters widely: a few large cycles do most of the damage, and 20 s may or may not catch them. The "
        "spectral methods give one number: the long run's.",
        choices=("It scatters widely", "It stays within a few percent", "It's always low", "It's always high"),
        why=(
            "",
            "A few large cycles do most of the damage, and 20 s may or may not catch them: the scatter is wide.",
            "It's low when the stretch misses the large cycles and high when it catches one: it scatters both ways.",
            "It's low when the stretch misses the large cycles and high when it catches one: it scatters both ways.",
        ),
        setup=dict(b=5.0, tab=TAB_DAMAGE),
        predict=True,
    )


def _damping_spec(rng: np.random.Generator) -> Question:
    base = OPENING
    zd = pick(rng, (3.0, 4.0, 5.0, 6.0))
    target = rounded(dirlik_hours(FatigueState("", "", zeta=zd)) / 1.1, 2)
    most = rounded(1.25 * zd, 2)

    def goal(s: FatigueState):
        return (
            kept("The shaking's level", s.level, base.level, "g²/Hz"),
            kept("The bracket's mass", s.arm, base.arm, "kg"),
            kept("The payload", s.payload, base.payload, "kg"),
            kept("The root's stiffness", s.k_arm, base.k_arm, "kN/m"),
            kept("The mount's stiffness", s.k_mount, base.k_mount, "kN/m"),
            kept("The slope", s.b, base.b),
            kept("S<sub>ref</sub>", s.s_ref, base.s_ref, "MPa"),
            at_most("The damping", s.zeta, most, "%"),
            at_least("Dirlik's life", dirlik_hours(s), target, "hours"),
        )

    return Question(
        f"The bracket as it opens (a welded detail, slope 3, 80 MPa at two million cycles) lasts "
        f"{number(dirlik_hours(base), 2)} hours by Dirlik. Raise its damping, no more than {number(most)} %, so that "
        f"Dirlik's life is {number(target, 2)} hours or more.",
        0,
        f"The RMS stress falls as 1/√ζ (Miles), so the damage as ζ<sup>−1.5</sup>, a little less with the payload's "
        f"mode in: {sig(zd, 6)} % gives {number(dirlik_hours(FatigueState('', '', zeta=zd)))} hours.",
        setup=dict(tab=TAB_DAMAGE),
        goal=goal,
        design=dict(zeta=zd, tab=TAB_DAMAGE),
    )


PROBLEMS = tuple(
    Problem(key, title, "fatigue_page", f"See {page_link('fatigue_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("basquin", "Cycles to failure", "sn", "The S–N curve", _basquin),
        ("miner", "Miner's sum", "miner", "Miner's rule", _miner),
        ("narrow-life", "A narrow band's life", "spectral", "Damage from the PSD", _narrow_life),
        ("rainflow", "Rainflow by hand", "rainflow", "Rainflow counting", _rainflow),
        ("overload", "A higher stress", "sn", "The S–N curve", _overload),
        ("second-mode", "Predict: a second mode", "spectral", "Damage from the PSD", _second_mode),
        ("steep-slope", "Predict: a steep curve", "sn", "The S–N curve", _steep_slope),
        ("short-record", "Predict: a short record", "record", "The record", _short_record),
        ("damping-spec", "Spec: damping for a life", "spectral", "Damage from the PSD", _damping_spec),
    )
)

TIPS = {
    "level": "<p>The base's shaking: a flat acceleration PSD from 10 to 250 Hz, in g²/Hz. Four times the level is "
    "twice the RMS.</p>",
    "arm": "<p>The bracket's own mass, lumped at its middle.</p>",
    "payload": "<p>What the bracket carries, on its mount.</p>",
    "k_arm": "<p>The bracket's stiffness at its root, where the stress is: the root spring's force times the stress "
    "factor (0.25 MPa a newton) is the stress.</p>",
    "k_mount": "<p>The payload's mount: soft, it isolates the payload below the bracket's own mode; stiff, the "
    "payload rides with the bracket.</p>",
    "zeta": "<p>Each spring's damping ratio.</p>",
    "b": "<p>The S–N curve's slope: N ∝ S<sup>−b</sup>. About 3 for welded joints, 5 to 10 for smooth machined "
    "parts. Changing it only reweighs what's counted.</p>",
    "s_ref": "<p>The stress range the detail survives two million cycles of (a weld detail's category).</p>",
}
CHAIN_TIP = (
    "<p>The bracket (left mass) on its root over the shaken base, and its payload (right) on the mount, live; the "
    "root's spring is outlined, its stress the trace's. Displacements are exaggerated, all alike.</p>"
    "<p><b>Drag the grips</b> as it runs: a mass's corner (heavier), a spring (stiffer), a damper (more damping): "
    "the run carries on, and the count starts again.</p>"
)
FORCES_TIP = (
    "<p>The forces on the bracket: its root's spring k₁s₁ and damper c₁ṡ₁ (s₁ the root's stretch), and the "
    "mount's pull k₂s₂ and c₂ṡ₂. Their sum is the bracket's mass times its acceleration. The stress is the root "
    "spring's force times the stress factor.</p>"
)
TRACE_TIP = "<p>The stress at the bracket's root (MPa) over the last few periods, ±σ dashed. A tick marks a change.</p>"
RAINFLOW_TIP = (
    "<p>The three-point (ASTM) rainflow count as it runs: the last reversals read, numbered; ringed, those still "
    "on the stack. When the newest range is at least the one before it, that one is counted and taken off: a "
    "solid line joins a full cycle's two reversals, a dashed one a half's. Slow the run to watch.</p>"
)
RANGES_TIP = (
    "<p>The counted ranges as a density (steps), against Rayleigh's (the narrow band's) and Dirlik's. Below, each "
    "weighted by the damage a range does, S<sup>b</sup>: where the damage comes from.</p>"
)
SN_TIP = (
    "<p>The S–N curve (log–log), and the counted cycles: how many had at least each range. Where the steps sit far "
    "left of the curve, the detail has much life left.</p>"
)
DAMAGE_TIP = (
    "<p>Miner's sum over the cycles counted since the last change, as it grows, against the straight lines the "
    "PSD says it should follow: Dirlik's and the narrow band's.</p>"
)

NOTES_HTML = load_notes("fatigue", figures=fatigue_figures.FIGURES, trials=trials_html(TRIALS))
