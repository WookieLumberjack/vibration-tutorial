"""The Modal coupling page's Things to try, practice problems, tooltips (`TIPS`, the tables' `HEADERS` and
`HEADER_TIPS`, the combos' names) and Theory notes, without Qt (#478 item 9); the egui port reads the tips from
`native/data/coupling_page.json`.

Its state, `CouplingTrial`, is `view_models/coupling.py`'s, which `ModalCouplingPage.apply_trial` sets up; each
trial's chain goes to the Simulation page. The Theory tab (`NOTES_HTML`, gathered without Qt by
`notes_pages.page_html`) is `theory/coupling_notes.html` with these trials' notes.

Working on it: `tests/numbers/test_numbers_coupling.py` checks the numbers the notes and trials quote; `tests/test_practice.py`
the problems over 50 seeds; `tests/test_readiness.py` that the trials and problems survive JSON.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..core import ChainSystem, modal_analysis
from ..core.modal_coupling import subsystems
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded
from ..view_models.coupling import TAB_MATRICES, TAB_SHAPES, CouplingTrial, chain
from ..view_models.text import number as sig
from . import coupling_figures
from .links import load_notes, page_link
from .trials_text import trials_html

__all__ = [
    "FRF_POINT_NAMES",
    "HEADERS",
    "HEADER_TIPS",
    "NOTES_HTML",
    "PROBLEMS",
    "SWEEP_NAMES",
    "TIPS",
    "TRIALS",
    "CouplingTrial",
]

TWO_PI = 2.0 * math.pi

SPLIT_TIP = (
    "<p>Split the chain after this mass. <b>A</b> is the masses up to it, on the ground as "
    "before. <b>B</b> is the rest; the spring and damper that joined it to A are tied to the "
    "ground instead.</p>"
    "<p>Each is solved on its own, one mode of each becomes a single-DOF oscillator, and the two "
    "oscillators are joined again, B's on A's.</p>"
)
A_MASS_TIP = (
    "<p>The mass of A's oscillator.</p>"
    "<p><b>Modal mass at the interface</b>, 1/φ<sub>tip</sub>² (φ mass-normalized): the mass of "
    "A's mode as its tip feels it. B is joined to A at A's tip, so this is the right one.</p>"
    "<p><b>Effective mass (base)</b>, Γ² with Γ = φᵀM1: the mass of A's mode as a shaking ground "
    "feels it. Right for B, which is joined at its base, but not for A. Choose it to see the "
    "difference.</p>"
)
RESIDUAL_TIP = (
    "<p>B's mass that is not in its chosen mode, m<sub>B</sub> − m<sub>eff</sub>, belongs to its "
    "other modes. Well below their frequencies they move rigidly with B's base, which is A's "
    "tip, so this mass rides on A's oscillator.</p>"
    "<p>With it (and the modal mass at the interface), the 2-DOF model is a Rayleigh–Ritz model "
    "of the chain, so its frequencies can only be too high.</p>"
)
SWEEP_TIP = (
    "<p><b>B's frequency:</b> B's springs are scaled so that f<sub>B</sub>/f<sub>A</sub> runs "
    "across the plot while the mass ratio μ stays as it is.</p>"
    "<p><b>Mass ratio:</b> all of B (masses and springs) is scaled so that μ runs across the plot "
    "while f<sub>B</sub> stays as it is.</p>"
    "<p>B's dampers are scaled with it, so its damping ratios stay the same.</p>"
)
SWEEP_NAMES = {"frequency": "B's frequency over A's", "mass": "Mass ratio μ (B's over A's)"}  # plain text: a combo's
FRF_POINT_TIP = (
    "<p>Where the force is applied and the response read (a drive-point FRF).</p>"
    "<p><b>A's tip (the interface):</b> the 2-DOF model's u<sub>a</sub>.</p>"
    "<p><b>B's tip (the free end):</b> where a force is usually applied. The 2-DOF model gives it as "
    "u<sub>a</sub> + Γφ<sub>tip</sub>(u<sub>b</sub> − u<sub>a</sub>): B moving with its base plus its "
    "mode relative to it (the shapes on the Mode shapes tab).</p>"
    "<p>Both views also show A and B on their own, each at its own tip: A with B removed, B with A "
    "removed and its base on the ground. Their peaks are the modes the oscillators stand for.</p>"
)
FRF_POINT_NAMES = {"interface": "A's tip (the interface)", "free": "B's tip (the free end)"}

# The page's tooltips and its tables' headers, read by native/app/src/coupling_page.rs and exported for the port
TIPS = {
    "trials": "<p>Each loads a chain into the Simulation page and splits and couples it to show one idea from the "
    "notes.</p>",
    "mode": "The mode of this subsystem that becomes its oscillator. Or click its row in the table below.",
    "split": SPLIT_TIP,
    "a_mass": A_MASS_TIP,
    "residual": RESIDUAL_TIP,
    "sweep": SWEEP_TIP,
    "frf_point": FRF_POINT_TIP,
}
HEADERS = {
    "subsystems": (
        "Mode",
        "fₙ [Hz]",
        "ζ modal",
        "Effective\nmass [kg]",
        "Share of\nits mass",
        "Modal mass at\ninterface [kg]",
    ),
    "oscillators": ("Oscillator", "m [kg]", "k [N/m]", "c [N·s/m]", "fₙ [Hz]", "ζ"),
    "results": ("2-DOF\nmode", "fₙ 2-DOF\n[Hz]", "ζ 2-DOF", "Chain\nmode", "fₙ chain\n[Hz]", "ζ chain", "Error", "MAC"),
}
HEADER_TIPS = {
    "subsystems": (
        "Mode r of A (grounded, tip free) or of B (its first spring and damper tied to ground). "
        "Click a row to couple that mode.",
        "Natural frequency of the subsystem on its own: Kφ = ω²Mφ",
        "Modal damping ratio φᵀCφ / (2ω), φ mass-normalized: the damping of the equivalent oscillator",
        "Γ² with Γ = φᵀM1: the mass of this mode that a motion of the subsystem's base (the ground) "
        "feels. They add up to the subsystem's mass. For B, whose base is A's tip, this is the mass "
        "of its oscillator.",
        "Effective mass as a fraction of the subsystem's total mass",
        "1/φ_tip² for A: the mass of this mode that A's tip feels, as for a vibration absorber's "
        "primary. B is joined to A at A's tip, so this is the mass of A's oscillator (by default).",
    ),
    "oscillators": (
        "The mode each oscillator stands for",
        "<p>m<sub>a</sub>: A's modal mass at the interface (or its effective mass), plus B's residual "
        "mass if added. m<sub>b</sub>: B's effective mass.</p>",
        "k = m ω²: the oscillator keeps its mode's natural frequency",
        "c = m φᵀCφ = 2ζωm: the oscillator keeps its mode's modal damping ratio",
        "Natural frequency of the oscillator on its own (without the residual mass)",
        "Damping ratio of the oscillator on its own",
    ),
    "results": (
        "<p>Mode of the 2-DOF model (ground – k<sub>a</sub> – m<sub>a</sub> – k<sub>b</sub> – m<sub>b</sub>)</p>",
        "Natural frequency of the 2-DOF model",
        "Exact damping ratio of the 2-DOF model (from its damped eigenvalues)",
        "The chain's mode whose shape the 2-DOF mode matches best (each 2-DOF mode a different one)",
        "Natural frequency of that mode of the whole chain",
        "Exact damping ratio of that mode of the whole chain",
        "<p>(f<sub>2-DOF</sub> − f<sub>chain</sub>) / f<sub>chain</sub>. With the modal mass at the "
        "interface and the residual mass the 2-DOF model is a Rayleigh–Ritz model, so its mode 1 is "
        "never below the chain's mode 1, nor its mode 2 below the chain's mode 2. Paired by shape with "
        "higher chain modes, the error can be negative.</p>",
        "Modal assurance criterion between the chain's mode and the 2-DOF mode drawn on the chain "
        "(Mode shapes tab). Low: the two modes are too far apart for this pairing to mean much.",
    ),
}

TRIALS = (
    CouplingTrial(
        "An absorber is already a 2-DOF model",
        "The Vibration absorber chain, split after m1: A is the machine, B the absorber, tuned to it with "
        "<m>μ</m> = 0.1. <then>The 2-DOF model is the chain itself, so the errors are 0. The two modes sit "
        "<m>√0.1</m> ≈ 32% of <m>f<sub>A</sub></m> apart, one either side.",
        **chain("absorber"),
        split=1,
    ),
    CouplingTrial(
        "Two equal halves",
        "The uniform chain split after m2. Both halves have the same mode 1, so <m>f<sub>B</sub> = "
        "f<sub>A</sub></m>, but <m>μ</m> = 1.27 is large: the modes are pushed far apart. The upper one is 4.9% too "
        "high, with a MAC of 0.96, because the halves' second modes aren't far off and are left out.",
        **chain("uniform"),
        split=2,
        predict=Prediction(
            "The uniform chain split after m2: both halves have the same mode 1 (f<sub>B</sub> = f<sub>A</sub>), but "
            "B is heavy (μ = 1.27). How far apart are the two coupled modes?",
            (
                "Close together, as under a light absorber",
                "Far apart",
                "At the same frequency",
            ),
            1,
            why=(
                'A close pair comes from a light B, μ small. Here B is the heavier half, μ = 1.27, and the splitting grows with √μ.',
                '',
                "Equal frequencies don't stay equal once coupled: the interface pushes them apart, the more the heavier B is.",
            ),
        ),
    ),
    CouplingTrial(
        "A light half, tuned",
        "m3 and m4 at 0.1 kg on 40 N/m springs: B is tuned to A with <m>μ</m> = 0.14, and the 2-DOF model is "
        "within 0.2% and 0.3%, both above the chain (the Rayleigh–Ritz bound). The Veering tab sweeps B's "
        "frequency: the two curves veer apart instead of crossing. Switch it to the mass ratio to see the "
        "splitting shrink as B gets lighter.",
        **chain("light"),
        split=2,
        predict=Prediction(
            "A light B (μ = 0.14) tuned to A. Where do the 2-DOF model's two frequencies fall against the chain's?",
            (
                "Below them",
                "One either side",
                "At or above them, within a fraction of a percent",
            ),
            2,
            ordered=True,
            why=(
                "The 2-DOF model holds the chain to two shapes, a Rayleigh–Ritz model: its frequencies can't fall below the true ones.",
                'Both err high: holding the structure to fewer shapes (Rayleigh–Ritz) only stiffens it.',
                '',
            ),
        ),
    ),
    CouplingTrial(
        "The wrong mass for A",
        "The same light half, with A's oscillator given its effective mass instead of its modal mass at the "
        "interface. The errors grow to 2.9% and −2.2%: no longer Rayleigh–Ritz, so they can have either sign.",
        **chain("light"),
        split=2,
        a_mass="effective",
        predict=Prediction(
            "A's oscillator given its effective mass instead of its modal mass at the interface. What happens to the "
            "2-DOF model's frequencies against the chain's?",
            (
                "Nothing: either mass will do",
                "They stay upper bounds, just less close",
                "Their errors grow, and can have either sign",
            ),
            2,
            why=(
                "The modal mass at the interface is what makes the oscillator A's mode. With the effective mass it's another model: 2.9 % and −2.2 % off.",
                "The bound holds only for a Rayleigh–Ritz model. With the effective mass it's no longer one, and the errors take either sign.",
                '',
            ),
        ),
    ),
    CouplingTrial(
        "A mode left out (8 masses)",
        "Eight masses split after m6, A's mode 2 coupled with B's mode 1. <then>The pair now stands for the "
        "chain's modes 2 and 3, but the lower is 14% too low with a MAC of 0.63: A's mode 1 moves the tip "
        "too and couples to B's just as much, but it is left out. The bound still holds by mode number: "
        "the 2-DOF mode 1 is above the chain's mode 1. The Mode shapes tab shows the mismatch.",
        **chain("eight"),
        split=6,
        mode_a=1,
        tab=TAB_SHAPES,
    ),
)


# Each question's numbers are printed round, and its answer is worked from them as printed.


def _tip_mass(rng: np.random.Generator) -> Question:
    m1, m2 = pick(rng, (1, 2, 5)), pick(rng, (0.5, 1, 2))
    k1, k2 = pick(rng, (400, 1000)), pick(rng, (200, 400, 1000))
    chain: dict[str, Any] = dict(masses=(m1, m2, 0.1, 0.1), springs=(k1, k2, 40.0, 40.0), dampers=(0.0,) * 4)
    A, _ = subsystems(CouplingTrial("", "", **chain).system(), 2)
    psi = rounded(A.Phi[0, 0] / A.Phi[1, 0], 3)
    m_tip = m1 * psi * psi + m2
    return Question(
        f"A is two masses, m1 = {sig(m1, 6)} kg and m2 = {sig(m2, 6)} kg (its tip). Its mode 1, scaled to 1 at the tip, is "
        f"φ̃ = ({number(psi)}, 1). What is its modal mass at the interface, the mass of A's oscillator?",
        m_tip,
        f"m<sub>tip</sub> = 1/φ<sub>tip</sub>² = φ̃<sup>T</sup>Mφ̃ with φ̃ scaled to 1 at the tip: {sig(m1, 6)} × "
        f"{number(psi)}² + {sig(m2, 6)} × 1² = {number(m_tip)} kg, less than A's {sig(m1 + m2, 6)} kg: per unit of tip motion the "
        "mode looks light.",
        unit="kg",
        setup=dict(**chain, tab=TAB_MATRICES),
    )


def _effective_mass(rng: np.random.Generator) -> Question:
    m3, m4 = pick(rng, (0.1, 0.2, 0.5)), pick(rng, (0.1, 0.2, 0.5))
    k3, k4 = pick(rng, (40, 100)), pick(rng, (20, 40, 100))
    chain: dict[str, Any] = dict(masses=(1.0, 1.0, m3, m4), springs=(400.0, 400.0, k3, k4), dampers=(0.0,) * 4)
    _, B = subsystems(CouplingTrial("", "", **chain).system(), 2)
    phi = B.Phi[:, 0]
    psi = rounded(phi[0] / phi[1], 3)
    gamma2 = (m3 * psi + m4) ** 2 / (m3 * psi * psi + m4)
    return Question(
        f"B is two masses on a held base, m3 = {sig(m3, 6)} kg and m4 = {sig(m4, 6)} kg. Its mode 1, scaled to 1 at m4, is "
        f"φ̃ = ({number(psi)}, 1). What is its effective mass, the mass of B's oscillator?",
        gamma2,
        f"For any scaling, Γ² = (φ̃<sup>T</sup>M<b>1</b>)²/(φ̃<sup>T</sup>Mφ̃) = ({sig(m3, 6)} × {number(psi)} + {sig(m4, 6)})² / "
        f"({sig(m3, 6)} × {number(psi)}² + {sig(m4, 6)}) = {number((m3 * psi + m4) ** 2)}/{number(m3 * psi * psi + m4)} = "
        f"{number(gamma2)} kg. The rest of B's {sig(m3 + m4, 6)} kg, {number(m3 + m4 - gamma2)} kg, is residual mass.",
        unit="kg",
        setup=dict(**chain, tab=TAB_MATRICES),
    )


def _oscillator_stiffness(rng: np.random.Generator) -> Question:
    m, f = pick(rng, (0.05, 0.1, 0.2, 0.5, 1.4)), pick(rng, (2, 5, 10, 20))
    k = m * (TWO_PI * f) ** 2
    return Question(
        f"A mode at {sig(f, 6)} Hz has an effective mass of {sig(m, 6)} kg. What stiffness does its equivalent oscillator get?",
        k,
        f"The oscillator keeps the mode's frequency: k = mω² = {sig(m, 6)} × (2π × {sig(f, 6)})² = {number(k)} N/m.",
        unit="N/m",
    )


def _tuned_gap(rng: np.random.Generator) -> Question:
    fa, mu = pick(rng, (2, 5, 10, 50)), pick(rng, (0.01, 0.02, 0.05, 0.1, 0.2))
    gap = math.sqrt(mu) * fa
    return Question(
        f"Two oscillators are tuned to the same {sig(fa, 6)} Hz and joined, B's on A's, with a mass ratio μ = {sig(mu, 6)}. How "
        "far apart are the two modes they split into?",
        gap,
        f"Tuned, the roots' product is ω<sub>a</sub>⁴ and their sum (2 + μ)ω<sub>a</sub>², so (ω₂ − ω₁)² = "
        f"μω<sub>a</sub>²: Δf = √μ f<sub>a</sub> = √{sig(mu, 6)} × {sig(fa, 6)} = {number(gap)} Hz, whatever μ is.",
        unit="Hz",
        tolerance=0.01,
    )


def _tuned_lower(rng: np.random.Generator) -> Question:
    fa, mu = pick(rng, (2, 5, 10, 50)), pick(rng, (0.01, 0.05, 0.1, 0.2, 0.5))
    lower = fa * math.sqrt(1 + mu / 2 - math.sqrt(mu + mu * mu / 4))
    return Question(
        f"Two oscillators are tuned to {sig(fa, 6)} Hz and joined, B's on A's, with μ = {sig(mu, 6)}. Where is the lower of the "
        "two modes?",
        lower,
        f"Tuned, ω²/ω<sub>a</sub>² = 1 + μ/2 ± √(μ + μ²/4): with the minus, "
        f"{number(1 + mu / 2 - math.sqrt(mu + mu * mu / 4), 4)}, so f₁ = {sig(fa, 6)} × √that = {number(lower)} Hz.",
        unit="Hz",
        tolerance=0.01,
    )


LIGHT = dict(masses=(1.0, 1.0, 0.1, 0.1), springs=(400.0, 400.0, 40.0, 40.0), dampers=(2.0, 2.0, 0.2, 0.2))


def _wrong_mass(rng: np.random.Generator) -> Question:
    return Question(
        "On the uniform four-mass chain split in half, A's oscillator is given its effective mass Γ² instead of its "
        "modal mass at the interface. What happens to the 2-DOF model's frequencies against the chain's?",
        0,
        "They're no longer an upper bound: mode 1 comes out 9.1 % high and mode 2 1.9 % low, against 1.1 % and "
        "4.9 % high with the modal mass at the interface. Only that mass (with the residual mass) makes the model "
        "Rayleigh–Ritz, on any chain.",
        choices=(
            "Their errors grow, and can now have either sign",
            "They stay upper bounds, just less close",
            "Nothing: either mass will do",
        ),
        why=(
            "",
            "Only the modal mass at the interface (with the residual mass) makes the model Rayleigh–Ritz, whose "
            "frequencies are bounds; with the effective mass mode 2 comes out 1.9 % low.",
            "The two masses differ, and only the modal mass at the interface keeps the model a Rayleigh–Ritz one: "
            "the effective mass moves both frequencies, mode 1's from 1.1 % to 9.1 % high.",
        ),
        setup=dict(masses=(1.0,) * 4, springs=(400.0,) * 4, dampers=(2.0,) * 4, a_mass="effective"),
        predict=True,
    )


def _no_residual(rng: np.random.Generator) -> Question:
    return Question(
        "B's residual mass is left off A's oscillator. Which way do the 2-DOF model's frequencies move?",
        0,
        "Up: the model loses mass that does move with A's tip (B's other modes, riding rigidly on it), so both "
        "frequencies rise, here from 0.2 % to 0.35 % high and from 0.33 % to 0.55 % high.",
        choices=("Both up", "Both down", "They don't move"),
        why=(
            "",
            "Leaving out mass raises a frequency: the residual mass rides with A's tip, and without it the model is "
            "lighter there.",
            "B's other modes ride rigidly on A's tip; their mass, the residual, moves with it, and leaving it off "
            "lightens the model.",
        ),
        setup=dict(**LIGHT, residual=False),
        predict=True,
    )


def _heavier_b(rng: np.random.Generator) -> Question:
    return Question(
        "B stays tuned to A, but is made four times as heavy (its masses and springs both ×4). What happens to the two "
        "coupled modes?",
        0,
        "They split further apart: at tuning they're √μ f<sub>A</sub> apart, and μ grew four times, so the gap "
        "about doubles (the chain's 1.63 and 2.35 Hz become 1.35 and 2.75 Hz).",
        choices=("They split about twice as far apart", "They split four times as far", "They move closer", "Nothing"),
        why=(
            "",
            "The split at tuning is √μ f<sub>A</sub>: four times the mass ratio is √4 = 2 times the split.",
            "A heavier absorber couples more strongly, pushing the two modes further apart, not closer.",
            "Tuned the same, B's frequency stays, but the mass ratio μ sets the split, √μ f<sub>A</sub>, and it "
            "grew four times.",
        ),
        setup=dict(masses=(1.0, 1.0, 0.4, 0.4), springs=(400.0, 400.0, 160.0, 160.0), dampers=(2.0, 2.0, 0.8, 0.8)),
        predict=True,
    )


def _detuned(rng: np.random.Generator) -> Question:
    return Question(
        "B is retuned to twice A's frequency (its springs ×4). What does coupling do to the two modes, against A's "
        "and B's own frequencies?",
        0,
        "It pushes them apart: the lower mode, mostly A, comes out below A's 1.97 Hz (1.81 Hz); the upper, mostly B, "
        "above B's 3.93 Hz (4.10 Hz). Far apart they don't split, each keeps its mode, shifted outwards.",
        choices=(
            "The lower moves below A's, the upper above B's",
            "Both stay where they were",
            "Both move up",
            "They meet in the middle",
        ),
        why=(
            "",
            "Coupling always pushes the modes apart: far from tuning they don't split, but each still shifts "
            "outwards a little.",
            "Coupling pushes the two apart: the lower goes down, the upper up.",
            "Coupled modes repel, never meet: the lower goes below A's, the upper above B's.",
        ),
        setup=dict(masses=(1.0, 1.0, 0.1, 0.1), springs=(400.0, 400.0, 160.0, 160.0), dampers=(2.0, 2.0, 0.8, 0.8)),
        predict=True,
    )


def _shared_damping(rng: np.random.Generator) -> Question:
    absorber = chain("absorber")
    return Question(
        "A machine with ζ = 0.025 carries an undamped absorber tuned to it. What damping do the two coupled modes get?",
        0,
        "About half each, the average: at exact tuning each coupled mode is half machine and half absorber, and here "
        "both come out at ζ = 0.012. That's how a tuned mass damper shares damping.",
        choices=("About half the machine's each", "The machine's 0.025 and 0", "None", "0.025 each"),
        why=(
            "",
            "At exact tuning each coupled mode is half machine and half absorber, so each gets about half the "
            "machine's damping.",
            "The machine's damper still works in both coupled modes, each of which is half machine.",
            "The machine's damping is shared, not copied: each mode is half machine, so it gets about half, 0.012.",
        ),
        setup=dict(**absorber, split=1),
        predict=True,
    )


def _split_spec(rng: np.random.Generator) -> Question:
    base = ChainSystem.uniform(3)
    A, _ = subsystems(base, 2)
    fa = float(A.fn_hz[0])
    md = pick(rng, (0.05, 0.08, 0.1, 0.15, 0.2))

    def chain(m3: float, ratio: float) -> dict:
        k3 = round(m3 * (TWO_PI * fa * ratio) ** 2, 2)
        return dict(masses=(1.0, 1.0, m3), springs=(400.0, 400.0, k3), dampers=(2.0, 2.0, 0.0))

    def gap(t: CouplingTrial) -> float:
        f = sorted(m.fn_hz for m in modal_analysis(t.system()).modes)
        return (f[1] - f[0]) / fa

    wanted = rounded(100 * gap(CouplingTrial("", "", **chain(md, 1.0))) / 1.05, 2)
    heaviest = rounded(1.25 * md, 2)

    def goal(t: CouplingTrial):
        three = len(t.masses) == 3
        tuned = math.sqrt(t.springs[2] / t.masses[2]) / TWO_PI / fa if three else math.nan
        return (
            Requirement("Three masses", f"{len(t.masses)}", three),
            *(
                kept(what, now, given, unit)
                for what, now, given, unit in (
                    ("m1", t.masses[0], 1.0, "kg"),
                    ("m2", t.masses[1] if three else math.nan, 1.0, "kg"),
                    ("k1", t.springs[0], 400.0, "N/m"),
                    ("k2", t.springs[1] if three else math.nan, 400.0, "N/m"),
                )
            ),
            Requirement(
                f"B tuned to A: f<sub>B</sub> within 2 % of {number(fa)} Hz",
                f"f<sub>B</sub>/f<sub>A</sub> = {number(tuned, 4)}",
                abs(tuned - 1) <= 0.02,
            ),
            at_least(
                "The chain's modes 1 and 2 apart, over f<sub>A</sub>", 100 * gap(t) if three else 0.0, wanted, "%"
            ),
            at_most("B's mass m3", t.masses[2] if three else math.inf, heaviest, "kg"),
        )

    return Question(
        f"A is the uniform chain's m1 and m2 (1 kg, 400 N/m each; its mode 1 at {number(fa)} Hz). On the Simulation "
        f"page, choose B, a single m3 on k3, so that B is tuned to A and the chain's first two modes split at least "
        f"{number(wanted, 2)} % of f<sub>A</sub> apart, with m3 no more than {number(heaviest, 2)} kg.",
        0,
        f"Tuned, the modes are √μ f<sub>A</sub> apart, μ = m3/m<sub>tip</sub> with A's modal mass at the interface "
        f"m<sub>tip</sub> = {number(float(A.tip_masses()[0]))} kg (B has no residual mass: it is one mass). So m3 ≥ "
        f"({number(wanted / 100, 3)})² × {number(float(A.tip_masses()[0]))} ≈ "
        f"{number((wanted / 100) ** 2 * float(A.tip_masses()[0]))} kg, and k3 = m3 (2π × {number(fa)})² keeps it "
        f"tuned: m3 = {sig(md, 6)} kg on k3 = {number(chain(md, 1.0)['springs'][2])} N/m splits them "
        f"{number(100 * gap(CouplingTrial("", "", **chain(md, 1.0))))} %.",
        setup=dict(**chain(md, 1.5), split=2),
        goal=goal,
        design=dict(**chain(md, 1.0), split=2),
    )


PROBLEMS = tuple(
    Problem(key, title, "coupling_page", f"See {page_link('coupling_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        (
            "tip-mass",
            "A's modal mass at the interface",
            "a-modal-mass",
            "A: its modal mass at the interface",
            _tip_mass,
        ),
        ("effective-mass", "B's effective mass", "effective-mass", "B: its effective mass", _effective_mass),
        ("oscillator-stiffness", "An oscillator's spring", "masses", "Which mass?", _oscillator_stiffness),
        ("tuned-gap", "Split by tuning", "splitting", "The 2-DOF system and mode splitting", _tuned_gap),
        ("tuned-lower", "The lower mode", "splitting", "The 2-DOF system and mode splitting", _tuned_lower),
        ("wrong-mass", "Predict: the wrong mass for A", "rayleigh-ritz", "Why this works", _wrong_mass),
        ("no-residual", "Predict: no residual mass", "effective-mass", "B: its effective mass", _no_residual),
        ("heavier-b", "Predict: a heavier B", "splitting", "The 2-DOF system and mode splitting", _heavier_b),
        ("detuned", "Predict: B far off", "splitting", "The 2-DOF system and mode splitting", _detuned),
        ("shared-damping", "Predict: shared damping", "damping", "Damping", _shared_damping),
        ("split-spec", "Spec: a split to order", "splitting", "The 2-DOF system and mode splitting", _split_spec),
    )
)

NOTES_HTML = load_notes("coupling_notes", figures=coupling_figures.FIGURES, trials=trials_html(TRIALS))
