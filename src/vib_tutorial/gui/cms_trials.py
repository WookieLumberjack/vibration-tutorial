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
from ..view_models.cms import CB, SUB_NAMES, CmsTrial, chain
from ..view_models.text import number as sig
from . import cms_figures
from .links import load_notes, page_link
from .trials_text import trials_html

STEP, HARMONIC = ForceKind.STEP, ForceKind.HARMONIC
TRIALS = (
    CmsTrial(
        "One substructure: Guyan",
        "No cut and no modes kept: only <m>x<sub>8</sub></m> is left, one DOF and one frequency, 0.630 Hz against "
        "the true 0.587 Hz (+7.3%). The Basis tab shows why: the one constraint mode is a straight line "
        "from the ground to the tip, so this is Rayleigh's quotient with a linear shape.",
        kept=(0,),
        tab=4,
    ),
    CmsTrial(
        "One substructure: one mode kept",
        "The first mode with the tip held (1.24 Hz) joins the basis. Mode 1 falls to 0.33% and mode 2 is "
        "7.4% high. Keep 2 and mode 3 is 4.4% high; keep all 7 (All modes) and every error is zero.",
        kept=(1,),
    ),
    CmsTrial(
        "Guyan, in time",
        "A step force at the tip on the Guyan model. It can only move in its one straight-line shape, so it "
        "rings at the wrong frequency and drifts in and out of phase with the full chain: the error swings "
        "between a small fraction and most of the tip motion. Raise the modes kept and watch the two "
        "chains lock together.",
        kept=(0,),
        tab=1,
        force=STEP,
    ),
    CmsTrial(
        "One substructure: Rubin",
        "Rubin with 1 mode. The free-interface modes of the only substructure are the chain's own modes, so "
        "mode 1 is exact, but mode 2 is 16% high: the residual flexibility gets the statics right, not the "
        "next mode.",
        kept=(1,),
        method="rubin",
    ),
    CmsTrial(
        "Cut at m4, one mode each",
        "4 DOFs (<m>q<sub>A1</sub>, q<sub>B1</sub>, x<sub>4</sub>, x<sub>8</sub></m>) instead of 8. Mode 1 is "
        "within 0.03%, mode 4 is 7% high with MAC 0.84, and modes 5 to 8 aren't in the model at all. "
        "Under <i>Substructures on their own</i>, A and B are identical three-mass pieces with a clamped "
        "mode at 2.44 Hz each; coupled, they split into modes 3 (2.84 Hz) and 4 (3.84 Hz), each carrying "
        "about half its energy.",
        interfaces=(3,),
    ),
    CmsTrial(
        "Cut at m4: Guyan",
        "Only the two boundary DOFs are left: mode 1 is still within 2%, mode 2 is 11% high. The reduced "
        "FRF matches at low frequency and drifts above mode 1. Click <i>All modes (exact)</i>: every error "
        "drops to zero, although the matrices look nothing like M and K.",
        interfaces=(3,),
        kept=(0,),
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
        "The interface at m7: the rule of thumb",
        "B is just the last spring, with no interior, so all the reduction happens in A. Here A keeps 3 "
        "modes (up to 3.97 Hz) and modes 1 to 4 are within 0.2%. Set A's modes kept to 1: 3 DOFs, and mode "
        "3 is 50% too high (MAC 0.27).",
        interfaces=(6,),
        kept=(3, 1),
        predict=Prediction(
            "The interface at m7 (B is just the last spring). If A keeps only one fixed-interface mode, how good is "
            "mode 3?",
            (
                "Exact",
                "Within a percent",
                "Badly off",
            ),
            2,
            ordered=True,
            why=(
                'Exact needs every interior mode kept, and A keeps one of its six.',
                "B has no interior, so all the reduction is in A, and one mode of A's six interior masses can't describe mode 3.",
                '',
            ),
        ),
    ),
    CmsTrial(
        "Driving at mode 4",
        "Cut at m4, 1 mode each, a harmonic force at the full chain's mode 4 (3.84 Hz). The Craig–Bampton "
        "model resonates at 4.11 Hz instead, so its tip moves 30% less and lags behind: the error is about "
        "half the motion. Keep 2 modes in each and it drops to 9%; keep 3 and the two chains move as one. "
        "(Tuned to mode 1, they stay within 1%.)",
        interfaces=(3,),
        tab=1,
        force=HARMONIC,
        tune=4,
    ),
    CmsTrial(
        "Three substructures",
        "Cut at m3 and m6, 1 mode in each of A, B and C: 6 DOFs, as with one cut at m4 and 2 modes each, "
        "but 3 of them are interfaces and the tip, and mode 4 is 2.3% high (one cut, 2 modes each: within "
        "0.71%). Click <i>Guyan</i>: 3 physical DOFs, and mode 3 is 16% high.",
        interfaces=(2, 5),
    ),
    CmsTrial(
        "Free interface: Rubin",
        "Cut at m4, 1 mode each, Rubin. B's one kept mode is now its rigid-body mode (B1 at 0 Hz, carrying "
        "83% of coupled mode 1's kinetic energy). Mode 1 is within 0.003% (Craig–Bampton: 0.02%) and mode 2 "
        "within 0.9%, but mode 4 is 10% high against Craig–Bampton's 7%. In the Basis tab the boundary "
        "columns are residual attachment modes, which already bend like the higher modes.",
        interfaces=(3,),
        method="rubin",
    ),
    CmsTrial(
        "Free interface: MacNeal",
        "Still 4 coordinates, but the boundary DOFs are massless, so there are only 2 modes: mode 1 is 0.6% "
        "high and mode 2 22%. Click <i>All modes</i>: 6 modes now, still not exact (mode 6 is 66% high), "
        "because the mass of B's discarded modes is gone. Drive it at mode 1 (Time response): the 0.6% "
        "matters on a mode this lightly damped, and the tip error grows to about half the motion.",
        interfaces=(3,),
        method="macneal",
        predict=Prediction(
            "Cut at m4 by MacNeal's method. If it kept every free-interface mode of both halves, would the reduced "
            "model be exact?",
            (
                "Yes, as Craig–Bampton's would be",
                "No: it drops the boundary's inertia",
            ),
            1,
            why=(
                "Craig–Bampton keeps the boundary's DOFs with their mass. MacNeal's are massless, so even with every mode kept the model lacks inertia: mode 6 is 66 % high.",
                '',
            ),
        ),
    ),
    CmsTrial(
        "Three methods compared",
        "Mode 3's error against the model's size, for each method. Every curve falls as modes are added; "
        "Craig–Bampton and Rubin reach the exact answer with all modes (drawn at the floor), MacNeal stays "
        "0.8% high, and for mode 3 Craig–Bampton and Rubin take turns in the lead. Select mode 1: Rubin is "
        "ahead at every size.",
        interfaces=(3,),
        tab=3,
        mode=3,
    ),
    CmsTrial(
        "Parts that float",
        "<m>k<sub>1</sub> = k<sub>2</sub></m> = 0, so m1 and m2 aren't held by anything but the interface. "
        "Craig–Bampton fails (m1 and m2 float when the boundary is held: switch to it and see), but the "
        "free-interface methods simply find more rigid-body modes in A.",
        interfaces=(3,),
        method="rubin",
        **chain(floating=True),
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
    ),
    CmsTrial(
        "Recovering a force",
        "2 modes each, driven at mode 4. <m>x<sub>b</sub></m> is within about 9%, the coupled recovery of x2 within "
        "15%, but its force in k2 is off by nearly 40%: a force is a difference of displacements, which "
        "brings out the truncated higher modes. The enhanced recovery puts them back (about 12%). Keep 3 "
        "(all) modes and every recovery but the boundary-only one is exact.",
        interfaces=(3,),
        kept=(2,),
        tab=2,
        force=HARMONIC,
        tune=4,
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
        ("reduced-dofs", "The reduced model's size", "boundary", "Boundary (master) and interior DOFs", _reduced_dofs),
        ("guyan-frequency", "Guyan's frequency", "basis", "What is a basis?", _guyan_frequency),
        ("guyan-error", "Guyan's error", "properties", "Properties worth knowing", _guyan_error),
        ("fixed-mode", "A fixed-interface mode", "craig-bampton", "The Craig–Bampton basis", _fixed_mode),
        ("upper-bound", "Predict: above or below", "properties", "Properties worth knowing", _upper_bound),
        ("all-modes", "Predict: every mode kept", "properties", "Properties worth knowing", _all_modes),
        ("macneal-all", "Predict: MacNeal, every mode", "free", "Free-interface methods", _macneal_all),
        ("late-cut", "Predict: the interface at m7", "craig-bampton", "The Craig–Bampton basis", _late_cut),
        (
            "fewest-spec",
            "Spec: the fewest coordinates",
            "boundary",
            "Boundary (master) and interior DOFs",
            _fewest_spec,
        ),
    )
)


NOTES_HTML = load_notes("cms_notes", figures=cms_figures.FIGURES, trials=trials_html(TRIALS))
