"""The FRF matrix page's Things to try, practice problems and Theory notes, without Qt (#478 item 9).

Its state, `FrfTrial`, is `view_models/frf_matrix.py`'s, which `FrfMatrixPage.apply_trial` sets up; each trial's
chain goes to the Simulation page. The Theory tab (`NOTES_HTML`, gathered without Qt by `notes_pages.page_html`) is
`theory/frf_matrix.html` with these trials' notes.

Working on it: `tests/numbers/test_numbers_frf_matrix.py` checks the numbers the notes and trials quote; `tests/test_practice.py`
the problems over 50 seeds; `tests/test_readiness.py` that the trials and problems survive JSON.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ..core import ChainSystem, modal_analysis
from ..core import force_id as fid
from ..core.practice import Prediction, Problem, Question, Requirement, at_most, kept, number, pick
from ..view_models import frf_forces
from ..view_models.frf_matrix import Expansion, FrfTrial, Quantity
from ..view_models.text import number as sig
from . import frf_figures
from .links import load_notes, page_link
from .trials_text import trials_html

__all__ = ["NOTES_HTML", "PROBLEMS", "TIPS", "TRIALS", "FrfTrial", "static_shares"]

# The page's tooltips, here so the port shows the same (`native_data`).
TIPS = {
    "trials": "<p>Each sets up the chain and the plots to show one idea from the notes. Loading one replaces the "
    "Simulation page's chain.</p>",
    "quantity": "<p>What each small plot shows. The large plot on the right shows the pair: magnitude with phase, or "
    "real with imaginary part.</p><p>The modal terms add as complex numbers, so their <b>real and imaginary parts "
    "add directly</b>; their magnitudes and phases do not.</p>",
    "expansion": "<p><b>Exact:</b> each eigenvalue pair of the state-space model contributes R/(iΩ − λ) + R*/(iΩ − "
    "λ*). The sum of all of them is the full solution for any damping.</p><p><b>Classical:</b> each undamped mode "
    "contributes φφᵀ/(ω<sub>r</sub>² − Ω² + 2iζ<sub>r</sub>ω<sub>r</sub>Ω). With non-proportional damping even the "
    "sum of all modes misses the full solution, because the coupling terms of ΦᵀCΦ are dropped.</p>",
    "build": "<p>Sum the modal terms from the first: the slider ticks the first ones and leaves the rest out, and "
    "<i>Start</i> on the run bar (Build H, Space) steps it from one term to all of them, so each mode's term can be "
    "seen adding its peak, and the dips appearing where neighboring terms cancel. Reset sums them all.</p>",
    "show_terms": "The large plot always draws them. In the grid they can crowd the small plots.",
    "shape": "<p>The force to identify: an impact (a half-sine), two of them, or a smooth random burst. It acts on the "
    "selected cell's column: click a cell to move it.</p>",
    "width": "<p>How long each impact lasts (a burst's smoothing).</p>",
    "measure": "<p>What the sensor on the selected cell's row measures. An accelerometer on the force's own mass feels "
    "it at once.</p>",
    "noise": "<p>The sensor's noise, as a share of its RMS.</p>",
    "method": "<p>How G f = y is solved: plainly (useless), keeping the first k singular directions, or Tikhonov's "
    "weighting s²/(s² + α²).</p>",
    "lam": "<p>Tikhonov's α, as log₁₀ α.</p>",
    "keep": "<p>How many singular directions truncated SVD keeps.</p>",
    "corner": "<p>Set α to the L-curve's corner.</p>",
    "discrepancy": "<p>The discrepancy principle: the α whose residual ‖Gf − y‖ is the noise's own size.</p>",
}

TRIALS = (
    FrfTrial(
        "A driving point (H22)",
        "Force and response both at <m>m<sub>2</sub></m>. Peaks and dips alternate, and the phase falls 180° at each peak and "
        "climbs back at each dip. Undamped, the dips would be at 1.97 Hz and 5.15 Hz (<m>m<sub>3</sub></m> and <m>m<sub>4</sub></m> vibrating on "
        "their own with <m>m<sub>2</sub></m> held) and 4.50 Hz (<m>m<sub>1</sub></m> between the ground and <m>m<sub>2</sub></m>). With the dampers the one at "
        "5.15 Hz, squeezed between the peaks at 4.88 and 5.98 Hz, is washed out to a shoulder.",
        output=1,
        inputs=(1,),
        predict=Prediction(
            "Force and response both at m2: a driving point. Undamped, between two neighboring peaks of its FRF, "
            "what is there? (The plot has the chain's dampers: compare it after.)",
            (
                "Never a dip",
                "Sometimes a dip, sometimes not",
                "Always an antiresonance",
            ),
            2,
            why=(
                "At a driving point every mode's term φ<sub>jr</sub>²/(ω<sub>r</sub>² − ω²) has a positive numerator, so between two peaks the sum crosses zero: a dip.",
                "That's a transfer FRF, whose numerators φ<sub>jr</sub>φ<sub>kr</sub> can change sign. At a driving point they're all positive: always a dip.",
                '',
            ),
        ),
    ),
    FrfTrial(
        "A force at a node (m3 in mode 2)",
        "Mode 2 has a node at <m>m<sub>3</sub></m> (its shape is 0.58, 0.58, 0, −0.58). <then>Pushing there can't excite it, and "
        "measuring there can't see it, so <m>H<sub>33</sub></m>, and the whole of row 3 and column 3, have no peak at 3.18 Hz. "
        "Click another cell in row 3: still no mode 2.",
        output=2,
        inputs=(2,),
    ),
    FrfTrial(
        "End to end (H14): no antiresonances",
        "Force at <m>m<sub>4</sub></m>, response at <m>m<sub>1</sub></m>. Between <m>m<sub>1</sub></m> and <m>m<sub>4</sub></m> <then>there is no chain left outside, so there are no "
        "dips, and the phase keeps falling by 180° at every peak, 720° in all. Compare <m>H<sub>22</sub></m>'s phase, which "
        "swings back up at each dip.",
        output=0,
        inputs=(3,),
        quantity=Quantity.PHASE,
    ),
    FrfTrial(
        "Truncate the high modes (H11)",
        "Modes 3 and 4 unticked, the real part shown. Near modes 1 and 2 the sum is close, but below them it "
        "sits low: modes 3 and 4 hold 24% of <m>m<sub>1</sub></m>'s static compliance (their residual flexibility), and the "
        "header lists each mode's share. Tick mode 3 back and the offset mostly closes.",
        output=0,
        inputs=(0,),
        quantity=Quantity.REAL,
        unticked=(3, 4),
        predict=Prediction(
            "Modes 3 and 4 left out of H11's sum. Below modes 1 and 2, how does the sum compare with the full FRF?",
            (
                "The same",
                "Too large",
                "Too small",
            ),
            2,
            why=(
                'The highest mode still adds φ<sub>jr</sub>²/ω<sub>r</sub>² to the static compliance: without it the sum falls short by that, its residual flexibility.',
                "At a driving point every mode's term starts positive at low frequency, φ<sub>jr</sub>²/ω<sub>r</sub>²: leaving one out can only take some away.",
                '',
            ),
        ),
    ),
    FrfTrial(
        "Two forces at once (m3 and m4)",
        "Unit forces at <m>m<sub>3</sub></m> and <m>m<sub>4</sub></m>, in phase, the response at <m>m<sub>4</sub></m>: the sum of <m>H<sub>43</sub></m> and <m>H<sub>44</sub></m>. <then>At mode 1 (1.11 Hz) "
        "<m>m<sub>3</sub></m> and <m>m<sub>4</sub></m> move together in the mode, the forces help each other and <m>m<sub>4</sub></m> moves almost twice as far. "
        "At mode 3 (4.88 Hz) they move in opposite directions, the forces fight, and the sum is smaller than "
        "either term alone.",
        output=3,
        inputs=(2, 3),
    ),
    FrfTrial(
        "Opposite signs: force at m3, response at m2 (H23)",
        "<m>k<sub>1</sub></m> = 200 N/m, force at <m>m<sub>3</sub></m>, response at <m>m<sub>2</sub></m>, on the "
        "Antiresonances tab. Modes 2 and 3 (2.86 and 4.67 Hz) have constants of opposite sign, so on their own they "
        "add. Yet the sum crosses zero twice between their peaks: at 3.18 Hz, <m>m<sub>4</sub></m> on its spring "
        "with <m>m<sub>3</sub></m> held, and at 3.90 Hz, <m>m<sub>1</sub></m> between <m>k<sub>1</sub></m> and "
        "<m>k<sub>2</sub></m> with <m>m<sub>2</sub></m> held. Opposite signs give none or two; click "
        "<m>H<sub>14</sub></m> for none.",
        output=1,
        inputs=(2,),
        stiffness=(200.0, 400.0, 400.0, 400.0),
        tab=1,
        predict=Prediction(
            "k1 softened to 200 N/m; force at m3, response at m2. Modes 2 and 3's constants φ<sub>2r</sub>φ<sub>3r</sub> "
            "have opposite signs. How many antiresonances lie between their two peaks?",
            ("None: opposite signs add", "One", "Two"),
            2,
            why=(
                "Usually, but not here. With opposite signs the sum starts and ends on the same side of zero, so it "
                "crosses an even number of times, and the other modes can make that two: the chain outside m2 to m3, "
                "held, has two frequencies between the peaks.",
                "One crossing takes constants of the same sign. With opposite signs the sum starts and ends on the "
                "same side of zero between the peaks, so it crosses an even number of times.",
                "",
            ),
        ),
    ),
    FrfTrial(
        "Which force made it? The plain inverse (H14)",
        "On the Forces tab, turned round: a 0.1 s impact on <m>m<sub>4</sub></m>, read as <m>m<sub>1</sub></m>'s "
        "displacement with 2 % noise. Every sample of the reading is a sum over the force's samples so far, "
        "<m>y = Gf</m>, <then>and solving it plainly fails: G's singular values span 9.31 decades, and dividing the noise "
        "by the smallest blows the force up to 1.3 million times its true peak. Press <i>α at the corner</i>: "
        "Tikhonov's α from the L-curve brings the impact back, within 39.7 %, spread and low, since "
        "<m>m<sub>1</sub></m> never felt its sharpest part.",
        output=0,
        inputs=(3,),
        method=fid.Method.INVERSE,
        tab=2,
    ),
    FrfTrial(
        "Measure where the force is (H44)",
        "The same impact, read by an accelerometer on <m>m<sub>4</sub></m> itself, solved with Tikhonov at "
        "<m>α</m> = 0.025: within 5.06 %. An acceleration feels the force at once (<m>a = F/m</m>, before any "
        "spring moves), so G's singular values span only 3.06 decades. Where the sensor is, and what it reads, "
        "matter more than how it's solved.",
        output=3,
        inputs=(3,),
        measure=fid.Output.ACCELERATION,
        log_lam=math.log10(0.025),
        tab=2,
        predict=Prediction(
            "The impact on m4, now read by an accelerometer on m4 itself rather than m1's displacement, and "
            "regularized. How close does the identified force come?",
            ("Further off than from m1", "About as close, 39.7 % off", "Much closer"),
            2,
            why=(
                "Nearer the force, the reading keeps more of it: G loses less, not more.",
                "The method is the same, but G isn't: an accelerometer on the force's own mass feels it at once, "
                "and G's singular values span far fewer decades.",
                "",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def static_shares(j: int, k: int) -> np.ndarray:
    """Each mode's share of the uniform 4-mass chain's static compliance H_jk(0) = (K⁻¹)_jk, in %: a mode with a
    node at m_j or m_k holds 0 (its share is round-off, which differs from machine to machine)."""
    system = ChainSystem.uniform(4)
    flexibility = np.linalg.inv(system.matrices()[2])[j, k]
    shares = np.array(
        [
            100.0 * m.shape_mass_normalized[j] * m.shape_mass_normalized[k] / m.omega_n**2 / flexibility
            for m in modal_analysis(system).modes
        ]
    )
    return np.where(np.abs(shares) < 1e-9, 0.0, shares)


def _static_compliance(rng: np.random.Generator) -> Question:
    j, k = sorted(int(v) for v in rng.integers(0, 4, 2))
    h = (j + 1) / 400.0
    return Question(
        f"The default chain: four 1 kg masses on four 400 N/m springs, the first to the ground. A steady force at "
        f"m{k + 1}: how far does m{j + 1} move per newton?",
        1e3 * h,
        f"Statically only the springs between the ground and the force stretch, each by the whole force; m{j + 1} "
        f"sits above {j + 1} of them: (K⁻¹)<sub>{j + 1}{k + 1}</sub> = min(j, k)/k = {j + 1}/400 = "
        f"{number(1e3 * h)} mm/N (Maxwell: the same either way round).",
        unit="mm/N",
        setup=dict(output=j, inputs=(k,), quantity=Quantity.REAL),
    )


def _mode_share(rng: np.random.Generator) -> Question:
    r = int(pick(rng, (1, 2, 3)))
    j = int(pick(rng, (0, 3)))
    share = float(static_shares(j, j)[r - 1])
    return Question(
        f"In the default four-mass chain, what share of m{j + 1}'s static compliance H<sub>{j + 1}{j + 1}</sub>(0) "
        f"does mode {r} hold?",
        share,
        f"H<sub>jj</sub>(0) = Σ φ<sub>jr</sub>²/ω<sub>r</sub>², so mode {r}'s share is "
        f"φ<sub>{j + 1}{r}</sub>²/ω<sub>{r}</sub>² over (K⁻¹)<sub>{j + 1}{j + 1}</sub> = {j + 1}/400: "
        f"{number(share)} %. The large plot's header lists every mode's.",
        unit="%",
        setup=dict(output=j, inputs=(j,), quantity=Quantity.REAL, expansion=Expansion.CLASSICAL),
    )


def _accelerance_limit(rng: np.random.Generator) -> Question:
    m = pick(rng, (0.5, 1, 2, 5, 10))
    return Question(
        f"A force pushes a {sig(m, 6)} kg mass in a chain of springs and masses. What does its driving-point accelerance "
        "level off at, far above every mode?",
        1.0 / m,
        f"Far above the modes the springs can't keep up and the mass is pushed alone: ẍ = F/m, so −Ω²H<sub>jj</sub> "
        f"→ 1/m = {number(1 / m)} 1/kg.",
        unit="1/kg",
    )


def _antiresonance(rng: np.random.Generator) -> Question:
    m2 = pick(rng, (0.5, 1, 2))
    k2 = pick(rng, (100, 200, 400, 800))
    f = math.sqrt(k2 / m2) / (2 * math.pi)
    return Question(
        f"Two masses: m<sub>1</sub> on a spring to the ground, and m<sub>2</sub> = {sig(m2, 6)} kg on k<sub>2</sub> = "
        f"{sig(k2, 6)} N/m to m<sub>1</sub>. At what frequency does the driving-point FRF H<sub>11</sub> have its "
        "antiresonance?",
        f,
        f"At an antiresonance m<sub>1</sub> stands still under the force: the chain beyond it vibrates on its own, "
        f"m<sub>2</sub> on k<sub>2</sub> with m<sub>1</sub> held, √(k<sub>2</sub>/m<sub>2</sub>)/2π = {number(f)} "
        "Hz. It's an absorber, whatever m<sub>1</sub> and k<sub>1</sub> are.",
        unit="Hz",
    )


def _count_dips(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (3, 4, 5, 6)))
    while True:
        j, k = sorted(int(v) for v in rng.integers(1, n + 1, 2))
        if (j - 1) + (n - k) > 0:
            break
    count = (j - 1) + (n - k)
    return Question(
        f"An undamped chain of {n} masses, the first on a spring to the ground. How many antiresonances does "
        f"H<sub>{j}{k}</sub> have?",
        count,
        f"One for each mass outside the stretch from m{j} to m{k}: the pieces of chain beyond it, with m{j} and m{k} "
        f"held, have their own natural frequencies. ({j} − 1) + ({n} − {k}) = {count}.",
        tolerance=0.01,
        setup=dict(output=j - 1, inputs=(k - 1,)) if n == 4 else None,
    )


def _mobility(rng: np.random.Generator) -> Question:
    h = pick(rng, (0.1, 0.2, 0.5, 1, 2))
    f = pick(rng, (2, 5, 10, 20))
    v = 2 * math.pi * f * 1e-3 * h
    return Question(
        f"A receptance measures {sig(h, 6)} mm/N at {sig(f, 6)} Hz. What is the mobility there?",
        v,
        f"For harmonic motion velocity is iΩ times displacement: |iΩH| = 2π × {sig(f, 6)} × {number(1e-3 * h)} = "
        f"{number(v)} m/(N·s).",
        unit="m/(N·s)",
    )


def _reciprocity(rng: np.random.Generator) -> Question:
    j, k = sorted(int(v) for v in rng.choice(4, 2, replace=False))
    return Question(
        f"m{k + 1} is pushed and m{j + 1} measured, then m{j + 1} pushed and m{k + 1} measured. How do the two FRFs "
        "compare?",
        0,
        "They are identical, magnitude and phase (Maxwell–Betti): M, C and K are symmetric, so H is.",
        choices=("Identical", "The same magnitude, phases opposite", "Different"),
        why=(
            "",
            "Reciprocity holds for the phase too: H<sub>jk</sub> = H<sub>kj</sub> as complex numbers, as M, C and K "
            "are symmetric.",
            "M, C and K are symmetric, so H is: pushing at one point and measuring at the other gives the same as "
            "the other way round (Maxwell–Betti).",
        ),
        setup=dict(output=j, inputs=(k,)),
        predict=True,
    )


def _truncated_static(rng: np.random.Generator) -> Question:
    return Question(
        "A driving-point FRF is summed from every mode but the highest. At low frequency, how does the sum compare "
        "with the full FRF?",
        0,
        "Too small: at a driving point every mode's term starts positive (φ<sub>jr</sub>²/ω<sub>r</sub>²), so leaving "
        "one out loses its share of the static compliance, its residual flexibility.",
        choices=("Too small", "Too large", "The same"),
        why=(
            "",
            "At a driving point every mode's term starts positive at low frequency, φ<sub>jr</sub>²/ω<sub>r</sub>²: "
            "leaving one out can only take some away.",
            "The highest mode still adds φ<sub>jr</sub>²/ω<sub>r</sub>² to the static compliance: without it the "
            "sum falls short by that, its residual flexibility.",
        ),
        setup=dict(output=0, inputs=(0,), quantity=Quantity.REAL, unticked=(4,), expansion=Expansion.CLASSICAL),
        predict=True,
    )


def _driving_point_dips(rng: np.random.Generator) -> Question:
    return Question(
        "Between two neighboring resonances of an undamped driving-point FRF, what is there?",
        0,
        "Always an antiresonance: both modes' constants φ<sub>jr</sub>² are positive, and between the peaks the "
        "lower is already mass-like and the upper still spring-like, so they cancel somewhere. (Damped, a dip "
        "squeezed between two close peaks can wash out to a shoulder, as H22's at 5.15 Hz does.)",
        choices=("Always an antiresonance", "Sometimes one, sometimes not", "Never one"),
        why=(
            "",
            "That's a transfer FRF, whose modes' constants can have either sign. At a driving point they're all "
            "positive, φ<sub>jr</sub>², so neighboring modes always cancel between their peaks.",
            "Between two peaks the lower mode is mass-like and the upper spring-like, opposite in sign; with both "
            "constants positive they cancel somewhere.",
        ),
        setup=dict(output=1, inputs=(1,)),
        predict=True,
    )


def _neighbor_signs(rng: np.random.Generator) -> Question:
    return Question(
        "Between two neighboring peaks of an undamped FRF, the two modes' constants φ<sub>jr</sub>φ<sub>kr</sub> "
        "have opposite signs. How many antiresonances can lie between the peaks?",
        0,
        "None or two: just above the lower peak and just below the upper one the sum is on the same side of zero, "
        "so it crosses an even number of times. Most often none; the other modes can make it two.",
        choices=("None or two", "Always none", "Exactly one"),
        why=(
            "",
            "Usually none, but the other modes can pull the sum through zero and back: two. Try k1 = 200 N/m and H23.",
            "One crossing takes the sum from one side of zero to the other, which takes constants of the same "
            "sign. With opposite signs it crosses an even number of times.",
        ),
        setup=dict(output=1, inputs=(2,), stiffness=(200.0, 400.0, 400.0, 400.0), tab=1),
        predict=True,
    )


def _truncation_spec(rng: np.random.Generator) -> Question:
    cells = ((0, 0), (1, 1), (0, 1), (1, 3), (2, 2), (3, 3), (0, 3))
    while True:
        j, k = cells[int(rng.integers(len(cells)))]
        most = pick(rng, (2, 5, 10))
        shares = static_shares(j, k)
        best = min(
            (subset for size in range(1, 5) for subset in itertools.combinations(range(4), size)),
            key=lambda c: (abs(100.0 - shares[list(c)].sum()) > most, len(c)),
        )
        if len(best) < 4:
            break

    def goal(t: FrfTrial):
        kept_modes = [r for r in range(4) if r + 1 not in t.unticked]
        error = abs(100.0 - float(shares[kept_modes].sum()))
        if error < 1e-9:
            error = 0.0  # every mode ticked: the shares' sum is 100 % to round-off
        return (
            Requirement(
                f"The cell H<sub>{j + 1}{k + 1}</sub>",
                f"H{t.output + 1}{'+'.join(str(i + 1) for i in t.inputs)}",
                t.output == j and t.inputs == (k,),
            ),
            at_most("Modes ticked", len(kept_modes), len(best)),
            at_most("The static compliance's error", error, most, "%"),
        )

    kept_text = ", ".join(str(r + 1) for r in best)
    return Question(
        f"Show H<sub>{j + 1}{k + 1}</sub> of the default chain and untick as many modes as you can while the ticked "
        f"ones' sum still gets its static compliance within {sig(most, 6)} % (the large plot's header gives the error).",
        0,
        "Each mode holds φ<sub>jr</sub>φ<sub>kr</sub>/ω<sub>r</sub>² of it: "
        + ", ".join(f"mode {r + 1} {number(v)} %" for r, v in enumerate(shares))
        + f". Keeping {len(best)} (mode{'s' if len(best) > 1 else ''} {kept_text}) is the fewest that does it"
        + (": off the diagonal the shares have signs, and some cancel." if j != k else "."),
        setup=dict(output=j, inputs=(k,), quantity=Quantity.REAL, expansion=Expansion.CLASSICAL),
        goal=goal,
        design=dict(
            output=j,
            inputs=(k,),
            quantity=Quantity.REAL,
            expansion=Expansion.CLASSICAL,
            unticked=tuple(r + 1 for r in range(4) if r not in best),
        ),
    )


def _filter_factor(rng: np.random.Generator) -> Question:
    s = pick(rng, (1e-3, 1e-4, 1e-5))
    ratio = pick(rng, (0.3, 1.0, 3.0, 10.0))
    lam = s * ratio
    factor = s * s / (s * s + lam * lam)
    return Question(
        f"Tikhonov regularization with α = {sig(lam, 2)}: by what factor does it keep the direction whose singular "
        f"value is s = {sig(s, 2)}?",
        factor,
        f"s²/(s² + α²) = 1/(1 + (α/s)²) = 1/(1 + {sig(ratio, 6)}²) = {number(factor)}. Directions with s ≫ α are kept "
        "whole, those with s ≪ α dropped, with a smooth step between.",
    )


def _identify_spec(rng: np.random.Generator) -> Question:
    target = pick(rng, (10.0, 12.0))

    def goal(t: FrfTrial):
        err = 100 * frf_forces.identify(t, t.system()).error
        return (
            kept("Noise", t.noise, 2.0, "%"),
            Requirement("The impact on m4 kept", "kept" if min(t.inputs) == 3 else "moved", min(t.inputs) == 3),
            Requirement(
                "An impact of 0.1 s",
                "kept" if t.shape is fid.Shape.IMPACT and t.width == 0.1 else "changed",
                t.shape is fid.Shape.IMPACT and t.width == 0.1,
            ),
            at_most("The identified force's error", err, target, "%"),
        )

    return Question(
        f"On the Forces tab, identify the 0.1 s impact on m4 within {sig(target, 6)} % (the error's norm against the "
        "force's), the noise left at 2 %: pick the sensor (the cell's row), what it reads and how it's solved.",
        0,
        "Read the acceleration on m4 itself (it feels the force at once, so G is well conditioned) and regularize "
        "with Tikhonov near α = 0.025: about 5 %. A displacement anywhere gets 27 % at best, whatever α, and an "
        "accelerometer on m3 15 %.",
        setup=dict(output=0, inputs=(3,), method=fid.Method.INVERSE, tab=2),
        goal=goal,
        design=dict(
            output=3,
            inputs=(3,),
            measure=fid.Output.ACCELERATION,
            method=fid.Method.TIKHONOV,
            log_lam=math.log10(0.025),
            tab=2,
        ),
    )


PROBLEMS = tuple(
    Problem(key, title, "frf_page", f"See {page_link('frf_page', anchor, section)}{more}.", make)
    for key, title, anchor, section, more, make in (
        (
            "static-compliance",
            "Static compliance",
            "truncation",
            "Truncation",
            ": the static compliance",
            _static_compliance,
        ),
        ("mode-share", "A mode's share", "truncation", "Truncation", "", _mode_share),
        ("accelerance-limit", "Accelerance far above", "three-forms", "Three forms", "", _accelerance_limit),
        ("antiresonance", "An antiresonance", "sum-of-modes", "Every term is a sum of modes", "", _antiresonance),
        ("count-dips", "Counting antiresonances", "sum-of-modes", "Every term is a sum of modes", "", _count_dips),
        ("mobility", "Mobility from receptance", "three-forms", "Three forms", "", _mobility),
        ("reciprocity", "Predict: swap force and sensor", "receptance-matrix", "The FRF matrix", "", _reciprocity),
        ("truncated-static", "Predict: the highest mode left out", "truncation", "Truncation", "", _truncated_static),
        (
            "driving-point-dips",
            "Predict: between two peaks",
            "sum-of-modes",
            "Every term is a sum of modes",
            "",
            _driving_point_dips,
        ),
        (
            "neighbor-signs",
            "Predict: opposite signs between two peaks",
            "antiresonances",
            "Where the dips are",
            "",
            _neighbor_signs,
        ),
        (
            "truncation-spec",
            "Spec: as few modes as will do",
            "truncation",
            "Truncation",
            ": each mode's share of the static compliance",
            _truncation_spec,
        ),
        ("filter-factor", "Tikhonov's filter factor", "regularization", "Regularization", "", _filter_factor),
        ("identify-spec", "Spec: identify an impact", "regularization", "Regularization", "", _identify_spec),
    )
)

NOTES_HTML = load_notes("frf_matrix", figures=frf_figures.FIGURES, trials=trials_html(TRIALS))
