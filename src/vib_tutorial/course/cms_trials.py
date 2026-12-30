"""The Substructuring page's Things to try, practice problems and notes (Qt-free: `links.NOTES_MODULES`).

Its state is `view_models/cms.py`'s `CmsTrial`: a trial is one, and a problem's `setup` its fields."""

from __future__ import annotations

import functools
import itertools
import math

import numpy as np

from ..core import (
    METHOD_NAMES,
    ChainSystem,
    ForceKind,
    compare_modes,
    component_mode_synthesis,
    kept_ranges,
    modal_analysis,
)
from ..core.modal import TWO_PI
from ..core.practice import Prediction, Problem, Question, Requirement, at_most, number, pick
from ..view_models.cms import CB, SUB_NAMES, TAB_RECOVERY, CmsTrial, chain
from ..view_models.text import number as sig
from . import cms_figures
from .links import load_notes, page_link
from .trials_text import trials_html

# ------------------------------------------------------------------ the controls' tips (shared with the port)
INTERFACE_TIP = (
    "<p>Cut the chain at these masses: click a mass to add or remove a cut. Each interface becomes a boundary (master) "
    "DOF shared by the substructures on either side, A from the ground, then B, C, ... The tip, where the force acts, "
    "is always a boundary DOF too.</p>"
    "<p>With no cut the whole chain is one substructure and the tip is its only boundary DOF: "
    "the smallest model, and the largest error.</p>"
    "<p>More cuts make smaller substructures, each with fewer modes to keep, but every interface "
    "stays in the reduced model as a physical DOF.</p>"
)
METHOD_ITEMS = (
    "Craig–Bampton (fixed interface)",
    "Rubin (free interface)",
    "MacNeal (free interface, massless residual)",
)  # the method box's items, in METHODS' order
METHOD_TIP = (
    "Craig–Bampton: modes of each substructure with its boundary held, plus static constraint "
    "modes.\nRubin: modes with the boundary free, plus the residual flexibility of the "
    "discarded modes (and their residual mass).\nMacNeal: as Rubin, but the residual "
    "flexibility has no mass, so the boundary DOFs carry no inertia.\n"
    "The Compare methods tab shows all three side by side."
)
TRIALS_TIP = (
    "<p>Each loads the 8-mass chain into the Simulation page and sets the cut, the "
    "modes kept and the method to show one idea from the notes.</p>"
)
COMPONENTS_TIP = (
    "Click a row to draw this component mode over the coupled mode it becomes "
    "(Modes & FRF tab). Click it again to clear."
)
TIME_TIP = (
    "<p>The full chain and the reduced model, stepped side by side with the same exact "
    "(first-order-hold) update and the same force F(t) at the tip. The reduced model's "
    "motion is recovered in physical coordinates, x = T r, so every difference between the two "
    "is the reduction error.</p>"
    "<p>A step shows the static error first (none for Craig–Bampton: its constraint modes are "
    "the exact static shapes) and then the ringing of the modes it gets wrong. Drive at a true "
    "natural frequency that the reduced model has shifted and the two drift out of phase; keep "
    "more modes and they lock together.</p>"
    "<p>Changing the model (method, interface, modes kept, or the chain) restarts both from rest.</p>"
)
RECOVERY_TIP = (
    "<p>The system-level (coupled) analysis solves only for the reduced coordinates "
    "p = [q, x<sub>b</sub>]: the kept component modes and the boundary DOFs. The interior masses "
    "are not in it. Afterwards each substructure <b>back-expands</b> them from r, and so recovers "
    "their motion and the forces in their springs (data recovery).</p>"
    "<p><b>Coupled solution:</b> the reduced model's own rows of T, "
    "x<sub>i</sub> = T<sub>ib</sub> x<sub>b</sub> + T<sub>iq</sub> q. For Craig–Bampton "
    "T<sub>ib</sub> = Ψ (the static shape the boundary drags the interior into) and "
    "T<sub>iq</sub> = Φ<sub>k</sub> (the kept fixed-interface modes).</p>"
    "<p><b>Boundary only:</b> the static shape alone, x<sub>i</sub> = −K<sub>ii</sub><sup>−1</sup>"
    "K<sub>ib</sub> x<sub>b</sub>, as when q was not kept from the system run. It misses all the "
    "interior's own vibration.</p>"
    "<p><b>Enhanced:</b> each substructure's interior re-solved on its own, with every one of its "
    "DOFs, and x<sub>b</sub>(t) from the coupled solve imposed. It recovers the modes the reduction "
    "truncated; what is left is the error in x<sub>b</sub> itself.</p>"
    "<p>Hollow, dashed masses in the lower chain are recovered; solid ones (the boundary) come "
    "straight from the coupled solve.</p>"
)
TIPS = {
    "interface": INTERFACE_TIP,
    "method": METHOD_TIP,
    "trials": TRIALS_TIP,
    "components": COMPONENTS_TIP,
    "time": TIME_TIP,
    "recovery": RECOVERY_TIP,
}


STEP, HARMONIC = ForceKind.STEP, ForceKind.HARMONIC
TRIALS = (
    CmsTrial(
        "One substructure: Guyan",
        "No cut and no modes kept: only <m>x<sub>8</sub></m> is left, one DOF and one frequency, <then>0.630 Hz against "
        "the true 0.587 Hz (+7.3%). The Basis tab shows why: the one constraint mode is a straight line "
        "from the ground to the tip, so this is Rayleigh's quotient with a linear shape.",
        kept=(0,),
        tab=4,
    ),
    CmsTrial(
        "One substructure: one mode kept",
        "The first mode with the tip held (1.24 Hz) joins the basis. <then>Mode 1 falls to 0.33% and mode 2 is "
        "7.4% high. Keep 2 and mode 3 is 4.4% high; keep all 7 (All modes) and every error is zero.",
        kept=(1,),
    ),
    CmsTrial(
        "Cut at m4, one mode each",
        "4 DOFs (<m>q<sub>A1</sub>, q<sub>B1</sub>, x<sub>4</sub>, x<sub>8</sub></m>) instead of 8. <then>Mode 1 is "
        "within 0.03%, mode 4 is 7% high with MAC 0.84, and modes 5 to 8 aren't in the model at all. "
        "Under <i>Substructures on their own</i>, A and B are identical three-mass pieces with a clamped "
        "mode at 2.44 Hz each; coupled, they split into modes 3 (2.84 Hz) and 4 (3.84 Hz), each carrying "
        "about half its energy.",
        interfaces=(3,),
    ),
    CmsTrial(
        "Cut at m4, two modes each",
        "6 DOFs. Every frequency stays above the true one. The kept fixed-interface modes reach 4.5 Hz "
        "(Matrices tab, step 3), and modes 1 to 3 (up to 2.8 Hz) are within 0.03%; mode 6 is still 2.7% "
        "high.",
        interfaces=(3,),
        kept=(2,),
        tab=5,
        predict=Prediction(
            "The 8-mass chain cut at m4, two fixed-interface modes kept in each half. How do the reduced model's "
            "frequencies compare with the chain's?",
            (
                "Some above, some below",
                "Each at or below the true one",
                "Each at or above the true one",
            ),
            2,
            why=(
                'Craig–Bampton keeps the boundary and a few fixed-interface modes: a Rayleigh–Ritz model, whose frequencies err high only.',
                'Holding the halves to a few shapes stiffens the model: every frequency comes out at or above the true one.',
                '',
            ),
        ),
    ),
    CmsTrial(
        "Driving at mode 4",
        "Cut at m4, 1 mode each, a harmonic force at the full chain's mode 4 (3.84 Hz). <then>The Craig–Bampton "
        "model resonates at 4.11 Hz instead, so its tip moves 30% less and lags behind: the error is about "
        "half the motion. Keep 2 modes in each and it drops to 9%; keep 3 and the two chains move as one. "
        "(Tuned to mode 1, they stay within 1%.)",
        interfaces=(3,),
        tab=1,
        force=HARMONIC,
        tune=4,
        predict=Prediction(
            "Cut at m4, one mode kept each side, the reduced model's mode 4 comes out 7 % high. Driven at the full "
            "chain's mode 4, how does the model's tip compare with the chain's?",
            (
                "About the same",
                "It moves less, and lags behind",
                "It moves far more",
            ),
            1,
            why=(
                "The model resonates at 4.11 Hz, not 3.84: driven below its own resonance it moves 30 % less, and "
                "the error is about half the motion.",
                "",
                "Far more would need the model to resonate at the drive; it resonates at 4.11 Hz, above it, so it "
                "moves less.",
            ),
        ),
    ),
    CmsTrial(
        "Free interface: Rubin",
        "Cut at m4, 1 mode each, Rubin. <then>B's one kept mode is now its rigid-body mode (B1 at 0 Hz, carrying "
        "83% of coupled mode 1's kinetic energy). Mode 1 is within 0.003% (Craig–Bampton: 0.02%) and mode 2 "
        "within 0.9%, but mode 4 is 10% high against Craig–Bampton's 7%. In the Basis tab the boundary "
        "columns are residual attachment modes, which already bend like the higher modes. Pick "
        "<i>MacNeal</i>: still 4 coordinates, but its boundary DOFs are massless, so there are only 2 modes, mode 1 0.6% "
        "high and mode 2 22%.",
        interfaces=(3,),
        method="rubin",
    ),
    CmsTrial(
        "Three methods compared",
        "Mode 3's error against the model's size, for each method. <then>Every curve falls as modes are added; "
        "Craig–Bampton and Rubin reach the exact answer with all modes (drawn at the floor), MacNeal stays "
        "0.8% high, and for mode 3 Craig–Bampton and Rubin take turns in the lead. Select mode 1: Rubin is "
        "ahead at every size.",
        interfaces=(3,),
        tab=3,
        mode=3,
    ),
    CmsTrial(
        "Back expansion after a step",
        "Cut at m4, 1 mode each, a step force; m2 and spring k2 plotted. The hollow masses are recovered, the "
        "solid ones come straight from the coupled solve. Once the ringing dies away every recovery agrees "
        "with the truth (the constraint modes are exact static shapes). While it rings, x2 is about 2% off "
        "from the coupled solution and 4% from the boundary alone: the gap is the q part. With Guyan the two "
        "recoveries are the same, both about 28% off.",
        interfaces=(3,),
        tab=2,
        force=STEP,
        predict=Prediction(
            "The same step on the chain cut at m4, reduced by Guyan instead: no fixed-interface modes kept. How do "
            "the coupled solution's recovery of the interior and the boundary alone's compare?",
            (
                "The coupled solution's is closer",
                "They are the same",
                "The boundary alone's is closer",
            ),
            1,
            why=(
                "The coupled solution's rows of T are Ψ x<sub>b</sub> + Φ<sub>k</sub>q, and with no modes kept there "
                "is no q to add: what is left is the boundary's static shape.",
                "",
                "The boundary alone is the static shape −K<sub>ii</sub><sup>−1</sup>K<sub>ib</sub>x<sub>b</sub>; "
                "with no modes kept the coupled solution's rows of T are that shape too, no better and no worse.",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed. The chain is the
# course's uniform one: 1 kg masses on 400 N/m springs, so √(k/m) = 20 rad/s.
ROOT = 20.0  # √(k/m), rad/s


def _reduced_dofs(rng: np.random.Generator) -> Question:
    cuts = sorted(int(c) for c in rng.choice(np.arange(1, 7), size=int(pick(rng, (1, 2))), replace=False))
    system = ChainSystem.uniform(8)
    ranges = kept_ranges(system, cuts, CB)
    kept = [int(rng.integers(0, hi + 1)) for _, hi in ranges]
    model = component_mode_synthesis(system, cuts, kept, CB)
    where = " and ".join(f"m{c + 1}" for c in cuts)
    each = ", ".join(f"{k} in {SUB_NAMES[s]}" for s, k in enumerate(kept))
    return Question(
        f"The 8-mass chain is cut at {where} and reduced by Craig–Bampton, keeping {each}. How many coordinates "
        "has the reduced model?",
        model.n_red,
        f"The boundary DOFs stay: the {len(cuts)} interface{'s' if len(cuts) > 1 else ''} and the tip, "
        f"{len(cuts) + 1}; each kept fixed-interface mode adds one modal coordinate, {sum(kept)}: "
        f"{model.n_red} in all, against 8.",
        unit="coordinates",
        tolerance=0.01,
        setup=dict(interfaces=tuple(cuts), kept=tuple(kept)),
    )


def _guyan(n: int) -> float:
    """The uniform chain's Guyan frequency (Hz) with only the tip kept: k/n over Σ m(i/n)²."""
    return math.sqrt((400.0 / n) / ((n + 1) * (2 * n + 1) / (6 * n))) / TWO_PI


def _guyan_frequency(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (3, 4, 5, 6, 8)))
    f = _guyan(n)
    mass = (n + 1) * (2 * n + 1) / (6 * n)
    return Question(
        f"A chain of {n} masses of 1 kg on {n} springs of 400 N/m, fixed at the ground, is reduced by Guyan to its tip "
        "alone (no cut, no modes kept). At what frequency is its one mode?",
        f,
        f"The constraint mode is the static shape under a tip force, a straight line x<sub>i</sub> = i/{n}: the tip "
        f"sees the springs in series, k/{n} = {number(400 / n)} N/m, and a mass Σ m(i/{n})² = (n + 1)(2n + 1)/6n = "
        f"{number(mass)} kg. f = √({number(400 / n)}/{number(mass)})/2π = {number(f)} Hz: Rayleigh's quotient with "
        "a straight line.",
        unit="Hz",
        setup=dict(**chain(n), kept=(0,), tab=4),
    )


def _guyan_error(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (3, 4, 5, 6, 8)))
    f = _guyan(n)
    true = 2 * ROOT * math.sin(math.pi / (2 * (2 * n + 1))) / TWO_PI
    error = 100 * (f / true - 1)
    return Question(
        f"The same chain of {n} masses (1 kg, 400 N/m), reduced by Guyan to its tip. By how many percent is its "
        "frequency above the chain's first mode?",
        error,
        f"Guyan gives {number(f)} Hz (k/{n} over Σ m(i/{n})²). A uniform fixed–free chain's modes are "
        f"ω<sub>j</sub> = 2√(k/m) sin((2j − 1)π/2(2n + 1)), so f<sub>1</sub> = 40 sin(π/{2 * (2 * n + 1)})/2π = "
        f"{number(true)} Hz: Guyan is {number(error)} % high, and never low.",
        unit="%",
        tolerance=0.03,
        setup=dict(**chain(n), kept=(0,)),
    )


def _fixed_mode(rng: np.random.Generator) -> Question:
    cut = int(pick(rng, (3, 4, 5, 6)))  # the interface mass, 1-based
    side = int(pick(rng, (0, 1)))
    inner = cut - 1 if side == 0 else 7 - cut
    w = 2 * ROOT * math.sin(math.pi / (2 * (inner + 1)))
    held = f"the ground and m{cut}" if side == 0 else f"m{cut} and the tip"
    return Question(
        f"The 8-mass chain (1 kg, 400 N/m) is cut at m{cut} for Craig–Bampton. At what frequency is substructure "
        f"{SUB_NAMES[side]}'s first fixed-interface mode?",
        w / TWO_PI,
        f"{SUB_NAMES[side]}'s interior is the {inner} mass{'es' if inner > 1 else ''} between {held}, both held: a "
        f"fixed–fixed chain, ω<sub>j</sub> = 2√(k/m) sin(jπ/2(p + 1)) with p = {inner}: ω₁ = 40 sin(π/{2 * (inner + 1)}) "
        f"= {number(w)} rad/s, {number(w / TWO_PI)} Hz.",
        unit="Hz",
        setup=dict(interfaces=(cut - 1,), kept=(1,)),
    )


def _upper_bound(rng: np.random.Generator) -> Question:
    return Question(
        "The 8-mass chain cut at m4, one fixed-interface mode kept in each half. How do the reduced model's "
        "frequencies compare with the chain's?",
        0,
        "Each is at or above the true one (0.02 % up to 7 % here): Craig–Bampton is a Rayleigh–Ritz projection, so "
        "it can only stiffen.",
        choices=("Each at or above the true one", "Each at or below", "Some above, some below"),
        why=(
            "",
            "Craig–Bampton is a Rayleigh–Ritz projection: restricting the motion can only stiffen, never soften.",
            "A Rayleigh–Ritz model's frequencies are each at or above the true one they stand for, every one.",
        ),
        setup=dict(interfaces=(3,), kept=(1,)),
        predict=True,
    )


def _all_modes(rng: np.random.Generator) -> Question:
    return Question(
        "Cut at m4, Craig–Bampton keeps every fixed-interface mode of both halves. How far off are its frequencies?",
        0,
        "Not at all: the basis then spans every motion the chain has, so it's the same model in other coordinates, "
        "however different its matrices look.",
        choices=("They're exact", "Within a percent", "A few percent high"),
        why=(
            "",
            "With every mode kept the basis spans every motion the chain has: it's the same model in other "
            "coordinates, exact.",
            "The error comes from the modes left out; with none left out there's nothing to stiffen it.",
        ),
        setup=dict(interfaces=(3,), kept=(8,), tab=5),
        predict=True,
    )


def _macneal_all(rng: np.random.Generator) -> Question:
    return Question(
        "Cut at m4, MacNeal's method keeps every free-interface mode of both halves. Is the reduced model exact?",
        0,
        "No: MacNeal's residual flexibility has no mass, so the boundary DOFs carry no inertia, and the model has only "
        "six modes (mode 5 is 3.9 % high, mode 6 66 %). Rubin, which keeps the residual mass, is exact here.",
        choices=("No: it drops the boundary's inertia", "Yes, as Craig–Bampton would be"),
        why=(
            "",
            "MacNeal's residual flexibility has no mass, so the boundary carries no inertia and the model has "
            "fewer modes than the chain: it isn't exact (Rubin's, with the residual mass, is).",
        ),
        setup=dict(interfaces=(3,), kept=(8,), method="macneal"),
        predict=True,
    )


def _late_cut(rng: np.random.Generator) -> Question:
    return Question(
        "The interface moves to m7 (B is just the last spring), and A keeps only one fixed-interface mode. How good "
        "is mode 3?",
        0,
        "Badly off, 51 % high (MAC 0.27): B has no interior, so all the reduction is in A, and one mode can't describe "
        "the third mode across A's six interior masses. Keep three in A and modes 1 to 4 are within 0.2 %.",
        choices=("Badly off", "Within a percent", "Exact"),
        why=(
            "",
            "B has no interior, so all the reduction is in A, and one mode of A's six interior masses can't "
            "describe mode 3.",
            "Exact needs every interior mode kept, and A keeps one of its six.",
        ),
        setup=dict(interfaces=(6,), kept=(1, 0)),
        predict=True,
    )


def _rubin_one(rng: np.random.Generator) -> Question:
    return Question(
        "The 8-mass chain, uncut, reduced by Rubin's method with one free-interface mode kept. How good is its first "
        "frequency?",
        0,
        "Exact: with no cut, the only substructure's free-interface modes are the chain's own modes, so the one kept "
        "is mode 1 itself. The residual flexibility gets the statics right, not the next mode: mode 2 is 16 % high.",
        choices=("Exact", "Within a percent", "A few percent high"),
        why=(
            "",
            "Uncut, the free-interface modes are the chain's own modes: the one kept is mode 1 itself, exact.",
            "Rubin's kept mode is the chain's mode 1 itself here, so nothing is held to the wrong shape.",
        ),
        setup=dict(kept=(1,), method="rubin"),
        predict=True,
    )


def _floating_parts(rng: np.random.Generator) -> Question:
    return Question(
        "The 8-mass chain with k<sub>1</sub> = k<sub>2</sub> = 0, so m1 and m2 hang on the rest, cut at m4. Which "
        "method can't reduce it?",
        0,
        "Craig–Bampton: it holds A's boundary and asks for A's modes, but with m4 held m1 and m2 still float, so "
        "K<sub>ii</sub> is singular. The free-interface methods just find more rigid-body modes in A, and keep them.",
        choices=("Craig–Bampton", "Rubin", "None: all three work"),
        why=(
            "",
            "Free-interface methods expect a floating part: its rigid-body modes are kept, as B's always are.",
            "Craig–Bampton's fixed-interface modes need A to stand with its boundary held, and m1 and m2 don't.",
        ),
        setup=dict(**chain(floating=True), interfaces=(3,), method="rubin"),
        predict=True,
    )


def _recovered_force(rng: np.random.Generator) -> Question:
    return Question(
        "Cut at m4, two modes kept each side, driven at the chain's mode 4. Which does the coupled model recover "
        "worse: m2's displacement, or the force in spring k<sub>2</sub>?",
        0,
        "The force, off by nearly 40 % where x<sub>2</sub> is off by about 15 %: a force is a difference of "
        "displacements, which brings out the truncated higher modes. The enhanced recovery puts them back.",
        choices=("The force in k2", "m2's displacement", "Both about the same"),
        why=(
            "",
            "A spring's force is the difference of its ends' displacements, which weights the short, truncated modes "
            "more: it's the worse of the two.",
            "Differencing two displacements brings out the higher modes the model left out, so the force is worse.",
        ),
        setup=dict(interfaces=(3,), kept=(2,), tab=TAB_RECOVERY, force=HARMONIC, tune=4),
        predict=True,
    )


@functools.cache
def _fewest(modes: int, worst: float) -> tuple[int, tuple[int, ...], tuple[int, ...]]:
    """The fewest Craig–Bampton coordinates that keep the 8-mass chain's first `modes` modes within `worst` %, up
    to two cuts: (count, cuts, kept)."""
    system = ChainSystem.uniform(8)
    full = modal_analysis(system)
    best = None
    cutsets = [()] + [(a,) for a in range(7)] + list(itertools.combinations(range(7), 2))
    for cuts in cutsets:
        ranges = kept_ranges(system, list(cuts), CB)
        for kept in itertools.product(*[range(lo, hi + 1) for lo, hi in ranges]):
            model = component_mode_synthesis(system, list(cuts), list(kept), CB)
            errors = [c.error for c in compare_modes(model, full)[:modes]]
            if all(e is not None and 100 * e <= worst for e in errors) and (best is None or model.n_red < best[0]):
                best = (model.n_red, tuple(cuts), tuple(kept))
    assert best is not None
    return best


def _fewest_spec(rng: np.random.Generator) -> Question:
    modes, worst = int(pick(rng, (2, 3, 4))), pick(rng, (0.1, 0.5, 1))
    count, cuts, kept = _fewest(modes, worst)

    def goal(t: CmsTrial):
        system = t.system()
        uniform = system.same_as(ChainSystem.uniform(8))
        ranges = kept_ranges(system, list(t.interfaces), t.method)
        wanted = [int(np.clip(k, lo, hi)) for k, (lo, hi) in zip(t.kept_in(len(ranges)), ranges)]
        model = component_mode_synthesis(system, list(t.interfaces), wanted, t.method)
        errors = [c.error for c in compare_modes(model, modal_analysis(system))[:modes]]
        known = [e for e in errors if e is not None]
        error = math.inf if len(known) < len(errors) else 100 * max(known)
        return (
            Requirement(
                "The 8-mass chain, as the Simulation page's trials set it",
                f"{system.n} masses" + ("" if uniform or system.n != 8 else ", changed"),
                uniform,
            ),
            Requirement("Craig–Bampton", METHOD_NAMES[t.method], t.method == CB),
            at_most(f"Modes 1 to {modes}'s largest error", error, worst, "%"),
            at_most("The reduced model's coordinates", model.n_red, count),
        )

    if cuts:
        each = ", ".join(f"{k} in {SUB_NAMES[s]}" for s, k in enumerate(kept))
        design = f"cut at {' and '.join(f'm{c + 1}' for c in cuts)}, keeping {each},"
    else:
        design = f"no cut, keeping {kept[0]} modes,"
    return Question(
        f"Reduce the 8-mass chain by Craig–Bampton (cut it where you like, keep what modes you like) so that its first "
        f"{modes} modes are within {sig(worst, 6)} %, with no more than {count} coordinates.",
        0,
        f"Each cut adds a boundary coordinate that a kept mode could have used, so cutting rarely pays here: "
        f"{design} is {count} coordinates (the fewest with up to two cuts). A cut can pay where it leaves a "
        "substructure with no interior, as one at m7 does.",
        setup=dict(kept=(0,)),
        goal=goal,
        design=dict(interfaces=cuts, kept=kept),
    )


PROBLEMS = tuple(
    Problem(key, title, "cms_page", f"See {page_link('cms_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("reduced-dofs", "The reduced model's size", "boundary", "Boundary and interior DOFs", _reduced_dofs),
        ("guyan-frequency", "Guyan's frequency", "guyan", "Guyan reduction", _guyan_frequency),
        ("guyan-error", "Guyan's error", "guyan", "Guyan reduction", _guyan_error),
        ("fixed-mode", "A fixed-interface mode", "craig-bampton", "The Craig–Bampton basis", _fixed_mode),
        ("upper-bound", "Predict: above or below", "basis", "Reduction: a tall basis", _upper_bound),
        ("all-modes", "Predict: every mode kept", "craig-bampton", "The Craig–Bampton basis", _all_modes),
        ("late-cut", "Predict: the interface at m7", "craig-bampton", "The Craig–Bampton basis", _late_cut),
        ("rubin-one", "Predict: Rubin, uncut", "free", "Free-interface methods", _rubin_one),
        ("macneal-all", "Predict: MacNeal, every mode", "free", "Free-interface methods", _macneal_all),
        ("floating-parts", "Predict: parts that float", "free", "Free-interface methods", _floating_parts),
        ("recovered-force", "Predict: a recovered force", "recovery", "Back expansion", _recovered_force),
        (
            "fewest-spec",
            "Spec: the fewest coordinates",
            "boundary",
            "Boundary and interior DOFs",
            _fewest_spec,
        ),
    )
)


NOTES_HTML = load_notes("cms_notes", figures=cms_figures.FIGURES, problems=PROBLEMS, trials=trials_html(TRIALS))
