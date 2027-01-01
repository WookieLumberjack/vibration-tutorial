"""Duffing & Mathieu's Things to try, practice problems, tips and notes (#478, page standard item 7).

Its state is `view_models/duffing.py`'s `DuffingTrial`; `native/app/src/duffing_page.rs` binds the page's controls to it
and runs it live (`view_models/live_duffing.py`). A trial is a setup to go back to: it sets the spring and what acts on
it, then starts the run its way (a sweep, a pluck, a hand putting the mass on the upper branch, or from rest), and says
what to look for. Its prediction is asked only once the reader has handled the oscillator (the app's `TrialBox`,
`native/app/src/trials.rs`), about a case they haven't tried.

Working on it: `tests/test_duffing_view.py` checks the trials' numbers against runs, `tests/test_practice.py` the
problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.duffing import TWO_PI, Duffing, Sweep, gap_stiffness, parametric_amplitudes, response_curve
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, kept, number, pick, rounded
from ..view_models.duffing import MODE_NAMES, MODES, TAB_CHART, TAB_PHASE, DuffingTrial
from ..view_models.live_duffing import DRIVE, FREE, PUMP
from ..view_models.text import number as sig
from . import duffing_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TIPS = {
    "mode": "<p>What acts on the mass. <b>Free:</b> nothing; pluck it and watch its frequency change as the swing "
    "dies away. <b>Drive the mass:</b> a force F cos φ. <b>Pump the spring:</b> no force, but the stiffness pulses "
    "as k(1 + μ cos φ), as a child pumps a swing; a little noise gives rest something to grow from.</p>",
    "mass": "<p>The mass m. Change it as it runs (or drag the handle on the mass): a heavier one is caught at rest, "
    "keeping the momentum.</p>",
    "stiffness": "<p>The spring's linear stiffness k: its stiffness for small swings.</p>",
    "damping": "<p>The viscous damping c.</p>",
    "cubic": "<p>The spring's cubic term k<sub>3</sub>: its force is kx + k<sub>3</sub>x³. Positive hardens the "
    "spring (a big swing is stiffer, so faster), negative softens it, down to nothing at the escape amplitude "
    "√(k/−k<sub>3</sub>), the potential's hilltop.</p>",
    "force": "<p>The drive's amplitude F: the force is F cos φ, φ turning at the frequency f.</p>",
    "pump": "<p>The pump's depth μ: the stiffness swings ±μk at the frequency f. Near f = 2f<sub>n</sub> rest "
    "turns unstable and the mass swings at half the pump's frequency.</p>",
    "freq": "<p>The drive's (or the pump's) frequency f. Changed as it runs, the phase carries on, so the force "
    "doesn't jump; typed during a sweep, it stops the sweep there.</p>",
    "sweep": "<p>Sweep the frequency across the plot, 120 s a leg (speed the run up to see it sooner): up, down, or "
    "there and back. Each drive cycle lands a dot, so the jumps show. Hold stops a sweep where it is.</p>",
    "theory": "<p>Draw harmonic balance's curves over the points: its stable and unstable steady swings, the "
    "backbone, and the spring without its cubic; on the Ince–Strutt tab, Floquet's chart.</p>",
}

STRIP_TIP = (
    "<p>The mass's displacement, the last 20 s. A dashed line marks a change: the motion carries on through it. "
    "Paused, drag the line at the end back to see the mass then.</p>"
)
FORCES_TIP = (
    "<p>The forces on the mass now: the spring's linear kx and its cubic k₃x³ apart (the cubic is what makes it "
    "nonlinear), the pump's μk cos φ x when the spring is pumped, the damper's cẋ, the drive's force, your hand's "
    "while you hold it, and (dashed) their sum, mẍ.</p>"
)
RESPONSE_TIP = (
    "<p>The amplitude against the frequency, built by hand. Hold a frequency until the swing settles and its point "
    "lands (filled; hollow, from before a change of the spring); a sweep's drive cycles land small dots, by "
    "direction, so its jumps show; a pluck's swings land theirs as it dies away, on the backbone. Pumped, the "
    "amplitude is the half harmonic's, ½X.</p><p><i>Show the theory</i> draws harmonic balance's curves: stable "
    "(solid), unstable (dashed: the middle branch), the backbone (dotted), the spring without its cubic (gray), and "
    "the jumps from the folds (thin).</p>"
)
PHASE_TIP = (
    "<p>The phase plane: the velocity against the displacement since the last change, the last few cycles. The dots "
    "are the Poincaré section, the state once a drive cycle: one dot for a steady swing at the drive's frequency, "
    "two for a swing at half of it, a cloud that never settles for chaos. Under it, the steady swing's harmonics: "
    "a cubic spring's response has 3X in it.</p>"
)
CHART_TIP = (
    "<p>The Ince–Strutt chart: the pump's frequency over the natural frequency against its depth μ. Each pump "
    "setting started from rest lands a point once it's known: filled where rest grew, hollow where it stayed. The "
    "ring is the pump now; click the chart to pump there, from rest.</p><p><i>Show the theory</i> draws Floquet's "
    "chart behind them, at this damping: how fast the linear spring's swing grows (colored) inside the tongues, "
    "which reach down toward Ω = 2ω<sub>n</sub>/n, and harmonic balance's first tongue (dashed).</p>"
)

UPPER_MM = 57.8  # the upper branch at 4 Hz, as the run lands it

TRIALS = (
    DuffingTrial(
        "Hardening spring: up, then down",
        "Driven by 2 N and swept up from 1.91 Hz, the swing rides the upper branch past the linear resonance "
        "(3.18 Hz): a big swing is a stiff one, so the curve leans right. Harmonic balance's upper branch ends at "
        "4.45 Hz, and the swing falls off it a little later, as the sweep overruns the fold, from about 71 mm to "
        "5 mm. Back down, it stays on the lower branch to its fold at 3.64 Hz and jumps up. Between the folds both "
        "branches are stable. Speed the run up to see it sooner, and show the theory.",
        sweep=Sweep.UP_DOWN,
        predict=Prediction(
            'A hardening spring driven by 2 N, swept up from 1.91 Hz past the linear resonance (3.18 Hz), then back down. Its swing…',
            (
                'follows one smooth curve both ways, peaking at 3.18 Hz',
                'follows one curve both ways, peaking above 3.18 Hz',
                'jumps: down at one frequency going up, up at a lower one coming down',
            ),
            2,
            why=(
                'A big swing is a stiff one, so the curve leans right and folds over: swept up it rides the upper branch to its fold and drops; back down it jumps up at the lower fold.',
                'It does lean past 3.18 Hz, but so far that it folds over: the sweep up drops off the upper branch, and the sweep down jumps up, lower.',
                '',
            ),
        ),
    ),
    DuffingTrial(
        "Softening spring: up, then down",
        "k<sub>3</sub> = −2×10⁴ N/m³, driven by 1.25 N. <then>A softening spring's curve leans left: swept up, the lower "
        "branch reaches its fold first, at 2.97 Hz, and the swing jumps up, from 36 mm to 65 mm; back down, the "
        "upper branch carries it below the resonance to its fold at 2.55 Hz, where it drops. The run jumps a "
        "little past each fold, as a sweep overruns it.",
        damping=0.8,
        cubic=-2e4,
        force=1.25,
        sweep=Sweep.UP_DOWN,
    ),
    DuffingTrial(
        "Two stable states",
        f"Held at 4 Hz, a hand sets the mass going on harmonic balance's upper branch: it stays there, and lands "
        f"{UPPER_MM} mm (harmonic balance, keeping one harmonic, says 58.3). Now Reset and Start it from rest: it "
        "settles on the lower branch, 8.80 mm. Two stable swings at one frequency, and between them a middle one, "
        "52.0 mm, that no run finds: it's unstable.",
        freq_hz=4.0,
        upper=True,
        predict=Prediction(
            "Held at 4 Hz, but started from rest. It settles at…",
            ("8.8 mm, the lower branch", "52 mm, the middle", "58 mm, the upper"),
            0,
            ordered=True,
            why=(
                "",
                "The middle swing is unstable: a run near it leaves it for one of the others.",
                "From rest the swing grows only until it meets the lower branch, which is stable: it stops there.",
            ),
        ),
    ),
    DuffingTrial(
        "Pluck it: the backbone",
        "Nothing acting, plucked from 50 mm. Its first whole swing, 43.2 mm, takes it at 3.69 Hz, and as it dies "
        "away its frequency falls toward the small swing's 3.18 Hz: each swing lands a point, and together they "
        "trace the backbone, <m>f = √(κ(a)/m)/2π</m> with <m>κ(a) = k + ¾k<sub>3</sub>a²</m>. Show the theory.",
        mode=FREE,
        pluck_mm=50.0,
        predict=Prediction(
            'Plucked from 50 mm on the hardening spring, nothing acting. As its swing dies away, its frequency…',
            (
                'rises',
                'stays the same',
                "falls toward the small swing's 3.18 Hz",
            ),
            2,
            ordered=True,
            why=(
                'A hardening spring is stiffest at the biggest swing: as the swing shrinks it softens, and the frequency falls.',
                "Only a linear spring's frequency is the same at every swing; this one's first swing is the fastest.",
                '',
            ),
        ),
    ),
    DuffingTrial(
        "Over the hilltop",
        "A softening spring, k<sub>3</sub> = −4×10⁴ N/m³: its force kx + k<sub>3</sub>x³ is back to zero at "
        "√(k/−k<sub>3</sub>) = 100 mm, the potential's hilltop. Let go from 102 mm, past it, the spring pushes "
        "outward and the mass runs away. Drag it back inside and let go.",
        mode=FREE,
        cubic=-4e4,
        pluck_mm=102.0,
        predict=Prediction(
            "A softening spring whose force is back to zero at 100 mm, the potential's hilltop. Let go from 102 mm, just past it. It…",
            (
                'swings back, slowly',
                'sits still at 102 mm',
                'runs away',
            ),
            2,
            why=(
                "Past the hilltop the spring pushes outward: there's nothing to bring it back.",
                "Only at the hilltop itself is there no force, and it's unstable there; at 102 mm the spring pushes outward.",
                '',
            ),
        ),
    ),
    DuffingTrial(
        "Pump a linear spring",
        "No force: the linear spring's stiffness pulses ±30 % at 6.37 Hz, twice its natural frequency, as a swing "
        "is pumped twice a swing. Rest is unstable there: the noise grows into a swing at half the pump's "
        "frequency, as <m>e<sup>σt</sup></m> with <m>σ ≈ (μ/4 − ζ)ω<sub>n</sub></m> = 0.05 ω<sub>n</sub>, and with "
        "nothing to stop it, it grows without bound. The Ince–Strutt tab lands its point inside the first tongue.",
        mode=PUMP,
        cubic=0.0,
        freq_hz=6.366,
        tab=TAB_CHART,
        predict=Prediction(
            "No force: the linear spring's stiffness pulses ±30 % at 6.37 Hz, twice its natural frequency, the mass at rest but for a little noise. Rest…",
            (
                'stays: nothing pushes it',
                "shakes at 6.37 Hz, the pump's",
                "grows into a swing at 3.18 Hz, half the pump's",
            ),
            2,
            why=(
                'Pumped at twice its frequency rest is unstable: the noise grows, as a swing pumped twice a swing does.',
                "A pumped spring swings, if at all, at half the pump's frequency.",
                '',
            ),
        ),
    ),
    DuffingTrial(
        "Pump a hardening spring",
        "The same pump on the hardening spring. As the swing grows its frequency rises out of the tongue, and it "
        "settles at 27.4 mm, at 3.18 Hz, half the pump's frequency (harmonic balance says 27.5).",
        mode=PUMP,
        freq_hz=6.366,
        predict=Prediction(
            'The same pump, ±30 % at 6.37 Hz, on the hardening spring. Rest grows into a swing, and then…',
            (
                "grows without bound, as the linear spring's does",
                'settles at a steady size',
                'dies away again',
            ),
            1,
            why=(
                'As the swing grows the hardening spring stiffens, its frequency rising out of the tongue: it settles.',
                '',
                'It keeps its swing: once its frequency has risen out of the tongue the growth stops, and the pump holds it there.',
            ),
        ),
    ),
    DuffingTrial(
        "Chaos",
        "No linear spring, light damping, a big drive: Ueda's <m>ẍ + 0.05ẋ + x³ = 7.5 cos t</m>, its clock sped up "
        "to 1 Hz. <then>The swing never repeats: on the Phase plane tab, the Poincaré section's dot, the state once a "
        "drive cycle, lands somewhere new each time, tracing out a strange attractor.",
        stiffness=0.0,
        damping=0.314,
        cubic=39.5,
        force=296.0,
        freq_hz=1.0,
        tab=TAB_PHASE,
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
def _backbone(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (0.5, 1, 2)), pick(rng, (200, 400, 1000))
    k3, a = pick(rng, (5e4, 1e5, 2e5)), pick(rng, (10, 20, 30, 40))  # a in mm
    osc = Duffing(m, k, 1.0, k3)
    kap = float(osc.kappa(a / 1000))
    f = float(osc.backbone_hz(a / 1000))
    return Question(
        f"A {sig(m, 6)} kg mass on a hardening spring, k = {sig(k, 6)} N/m and k₃ = {sig(k3, 6)} N/m³, swings freely at {sig(a, 6)} mm. At "
        "what frequency, by harmonic balance?",
        f,
        f"The spring acts on the first harmonic as κ(a) = k + ¾ k₃ a² = {sig(k, 6)} + 0.75 × {sig(k3, 6)} × {sig(a / 1000, 6)}² = "
        f"{number(kap)} N/m, so f = √(κ/m)/2π = {number(f)} Hz, against {number(osc.natural_hz)} Hz for small "
        "swings.",
        unit="Hz",
        setup=dict(mode=FREE, mass=m, stiffness=k, cubic=k3, damping=0.5),
    )


def _stiffening(rng: np.random.Generator) -> Question:
    k, k3, a = pick(rng, (200, 400, 1000)), pick(rng, (5e4, 1e5, 2e5, 5e5)), pick(rng, (10, 20, 30))
    added = 100 * 0.75 * k3 * (a / 1000) ** 2 / k
    return Question(
        f"A spring with k = {sig(k, 6)} N/m and k₃ = {sig(k3, 6)} N/m³ swings at {sig(a, 6)} mm. By how many percent does the cubic "
        "stiffen it, as harmonic balance sees it?",
        added,
        f"κ(a) = k + ¾ k₃ a²: the cubic adds ¾ k₃ a²/k = 0.75 × {sig(k3, 6)} × {sig(a / 1000, 6)}²/{sig(k, 6)} = {number(added)} %.",
        unit="%",
    )


def _escape(rng: np.random.Generator) -> Question:
    k, k3 = pick(rng, (100, 400, 1000, 2500)), pick(rng, (-1e4, -2e4, -4e4, -1e5))
    x = math.sqrt(k / -k3)
    return Question(
        f"A softening spring, k = {sig(k, 6)} N/m and k₃ = {f"{sig(k3, 6)}".replace("-", "−")} N/m³. Past what amplitude does it push the mass "
        "outwards (its escape amplitude)?",
        1000 * x,
        f"k x + k₃ x³ is back to zero at x = √(k/−k₃) = √({sig(k, 6)}/{number(-k3)}) = {number(1000 * x)} mm, the "
        "potential's hilltop. (The force peaks at 1/√3 of that.)",
        unit="mm",
        setup=dict(mode=FREE, stiffness=k, cubic=k3, damping=0.8),
    )


def _pump_frequency(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (0.5, 1, 2, 5)), pick(rng, (100, 400, 1000, 4000))
    fn = math.sqrt(k / m) / TWO_PI
    return Question(
        f"A {sig(m, 6)} kg mass on a {sig(k, 6)} N/m spring. At what frequency should its stiffness pulse to swing it hardest "
        "from rest (the first tongue's center)?",
        2 * fn,
        f"f<sub>n</sub> = √(k/m)/2π = {number(fn)} Hz; the principal parametric resonance pumps at twice it, "
        f"{number(2 * fn)} Hz, and the mass swings at {number(fn)} Hz, half the pump's frequency.",
        unit="Hz",
        setup=dict(mode=PUMP, mass=m, stiffness=k, cubic=0.0, pump=0.3, freq_hz=rounded(2 * fn, 4)),
    )


def _threshold(rng: np.random.Generator) -> Question:
    m, k, zeta = pick(rng, (0.5, 1, 2)), pick(rng, (100, 400, 1000)), pick(rng, (0.005, 0.01, 0.02, 0.05))
    c = 2 * zeta * math.sqrt(k * m)
    return Question(
        f"A {sig(m, 6)} kg mass on a {sig(k, 6)} N/m spring with damping c = {number(c)} N·s/m. Pumped at exactly twice its "
        "natural frequency, how deep must the pump μ be to make rest unstable?",
        4 * zeta,
        f"At Ω = 2ω<sub>n</sub>, (k − mΩ²/4)² + (cΩ/2)² = (μk/2)² leaves c ω<sub>n</sub> = μk/2, so μ = 2cω<sub>n</sub>/k "
        f"= 4ζ, with ζ = c/2√(km) = {number(zeta)}: μ = {number(4 * zeta)}.",
        tolerance=0.02,
    )


def _growth_time(rng: np.random.Generator) -> Question:
    fn, zeta, mu = pick(rng, (2, 3.18, 5, 10)), pick(rng, (0.005, 0.01, 0.02)), pick(rng, (0.1, 0.2, 0.3))
    rate = (mu / 4 - zeta) * TWO_PI * fn
    return Question(
        f"A spring with f<sub>n</sub> = {sig(fn, 6)} Hz and ζ = {sig(zeta, 6)} is pumped at 2f<sub>n</sub> with μ = {sig(mu, 6)}. How "
        "long does a small swing take to grow e times?",
        1 / rate,
        f"σ ≈ (μ/4 − ζ) ω<sub>n</sub> = ({sig(mu, 6)}/4 − {sig(zeta, 6)}) × 2π × {sig(fn, 6)} = {number(rate)} /s, so 1/σ = "
        f"{number(1 / rate)} s. (Floquet's exact rate is within 1 % of this here.)",
        unit="s",
    )


def _settled_swing(rng: np.random.Generator) -> Question:
    m, k, c = 1.0, 400.0, 1.0
    k3, mu = pick(rng, (5e4, 1e5, 2e5)), pick(rng, (0.2, 0.3, 0.4))
    f = pick(rng, (6.4, 6.6, 6.8))
    osc = Duffing(m, k, c, k3, 0.0, mu)
    w = TWO_PI * f
    d = math.sqrt((mu * k / 2) ** 2 - (c * w / 2) ** 2)
    kap = m * w * w / 4 + d
    a = math.sqrt((kap - k) / (0.75 * k3))
    amps, stable = parametric_amplitudes(osc, f)
    assert abs(amps[stable].max() - a) < 1e-9 * a
    return Question(
        f"A 1 kg mass on a hardening spring, k = 400 N/m, k₃ = {sig(k3, 6)} N/m³, c = 1 N·s/m, its stiffness pumped by "
        f"μ = {sig(mu, 6)} at {sig(f, 6)} Hz. What amplitude does its half-harmonic swing settle at?",
        1000 * a,
        f"x = a cos(Ωt/2 − θ): (κ(a) − mΩ²/4)² + (cΩ/2)² = (μk/2)². The stable branch is the one detuned the "
        f"cubic's way: κ(a) = mΩ²/4 + √((μk/2)² − (cΩ/2)²) = {number(m * w * w / 4)} + {number(d)} = {number(kap)} "
        f"N/m, so ¾ k₃ a² = {number(kap - k)} N/m and a = {number(1000 * a)} mm.",
        unit="mm",
        setup=dict(mode=PUMP, cubic=k3, pump=mu, freq_hz=f),
    )


def _lean(rng: np.random.Generator) -> Question:
    return Question(
        "A hardening spring (k = 400 N/m, so 3.18 Hz for small swings) is swept up in frequency. Where does its "
        "swing jump down?",
        0,
        "Above the linear resonance, at 4.45 Hz: the curve leans right along the backbone, a big swing being a stiff "
        "one, and the upper branch carries the mass past 3.18 Hz to its fold.",
        choices=("Above 3.18 Hz", "At 3.18 Hz", "Below 3.18 Hz"),
        why=(
            "",
            "That's a linear spring's peak. A hardening spring is stiffer at a big swing, so the curve leans right "
            "and the upper branch carries on past 3.18 Hz.",
            "That's a softening spring, leaning left. A hardening one leans right, and jumps down above 3.18 Hz.",
        ),
        setup=dict(sweep=Sweep.UP),
        predict=True,
    )


def _hysteresis(rng: np.random.Generator) -> Question:
    return Question(
        "The same hardening spring is swept up, then back down. Where does it jump up on the way down, against where "
        "it jumped down on the way up?",
        0,
        "Lower: the lower branch's fold is at 3.64 Hz, the upper one's at 4.45 Hz. Between them both branches are "
        "stable, and which the mass is on depends on where it came from.",
        choices=("Lower", "At the same frequency", "Higher"),
        why=(
            "",
            "The two folds are at different frequencies, 3.64 and 4.45 Hz; between them both branches are stable, "
            "and which one it's on depends on where it came from.",
            "On the way down the mass is on the lower branch, whose fold, at 3.64 Hz, is below the upper's 4.45 Hz.",
        ),
        setup=dict(sweep=Sweep.UP_DOWN),
        predict=True,
    )


def _softening(rng: np.random.Generator) -> Question:
    return Question(
        "A softening spring (k₃ < 0, 3.18 Hz for small swings) is swept up. Where does its swing jump?",
        0,
        "Up, below 3.18 Hz (at 2.97 Hz): a softening spring's curve leans left, so the lower branch reaches its fold "
        "first and the mass jumps up to the upper one.",
        choices=("Up, below 3.18 Hz", "Down, above 3.18 Hz", "Nowhere: it softens smoothly"),
        why=(
            "",
            "That's a hardening spring, leaning right. A softening spring's curve leans left, so on the way up the "
            "lower branch folds first, below 3.18 Hz, and the swing jumps up.",
            "Driven hard enough, a softening spring's curve leans left far enough to fold, so the swing jumps.",
        ),
        setup=dict(damping=0.8, cubic=-2e4, force=1.25, sweep=Sweep.UP),
        predict=True,
    )


def _half_frequency(rng: np.random.Generator) -> Question:
    return Question(
        "No force, but the spring's stiffness pulses ±30 % at 6.37 Hz, twice its natural frequency. At what frequency "
        "does the mass end up swinging?",
        0,
        "At half the pump's, 3.18 Hz: each pulse comes when the stretch adds energy, twice a swing. Rest is unstable "
        "there, and the noise grows into the swing.",
        choices=("3.18 Hz, half the pump's", "6.37 Hz, the pump's", "12.7 Hz, twice the pump's", "It stays at rest"),
        why=(
            "",
            "The pump changes the stiffness, it doesn't push: the swing it grows is at the natural frequency, half "
            "the pump's, each pulse adding energy twice a swing.",
            "Pumping at twice f<sub>n</sub> grows a swing at f<sub>n</sub>: the stiffness pulses twice a swing.",
            "At twice the natural frequency rest is unstable: the slightest noise grows into the swing.",
        ),
        setup=dict(mode=PUMP, cubic=0.0, pump=0.3, freq_hz=rounded(20.0 / math.pi, 4)),
        predict=True,
    )


def _gap_stiffness(rng: np.random.Generator) -> Question:
    k = pick(rng, (5e3, 1e4, 2e4))
    gap = pick(rng, (1.0, 2.0))
    amp = gap * pick(rng, (1.5, 2.0, 3.0, 5.0))
    r = gap / amp
    keq = float(gap_stiffness(k, gap * 1e-3, amp * 1e-3))
    return Question(
        f"A spring of {sig(k, 6)} N/m behind a {sig(gap, 6)} mm gap (it pushes only once the stretch passes the gap) "
        f"swings at {sig(amp, 6)} mm amplitude. What stiffness does its first harmonic add, in N/m?",
        keq,
        f"With r = δ₀/a = {sig(gap, 6)}/{sig(amp, 6)} = {number(r)}, k<sub>eq</sub> = k<sub>g</sub>(1 − (2/π)(arcsin r + "
        f"r√(1 − r²))) = {sig(k, 6)} × (1 − 0.6366 × ({number(math.asin(r))} + {number(r * math.sqrt(1 - r * r))})) = "
        f"{number(keq)} N/m. It rises from 0 at the gap toward k<sub>g</sub> far past it: a gap stiffens as the level "
        "grows.",
        unit="N/m",
    )


def _gap_level(rng: np.random.Generator) -> Question:
    return Question(
        "A structure with a gap (a spring that only touches once a stretch passes a clearance) is tested at two "
        "levels so low that the stretch never reaches it. What do its two FRFs show?",
        0,
        "The same FRF, the linear one: the gap never closes, so nothing nonlinear happens. A level test only tests "
        "the levels it's run at: test at the levels the structure works at.",
        choices=(
            "The same, linear FRF",
            "A peak leaning to higher frequency",
            "Jumps between sweeping up and down",
            "Odd harmonics in the response",
        ),
        why=(
            "",
            "A peak leans when the stiffness changes with the amplitude; the gap never closes here, so the "
            "stiffness is the linear one.",
            "Jumps come with a leaning peak, at levels where the gap closes; here it never does.",
            "Harmonics need a force that isn't in proportion to the motion; with the gap open, every force is.",
        ),
    )


def _friction_level(rng: np.random.Generator) -> Question:
    return Question(
        "A structure with Coulomb friction is tested at a low and then a high force. How does its peak FRF |X/F| "
        "change?",
        0,
        "It rises: friction is a fixed force, so at a higher level it's a smaller share of the motion's forces and "
        "damps less (its describing function is an equivalent damper c<sub>eq</sub> = 4F<sub>f</sub>/πΩa, falling as "
        "a grows).",
        choices=("It rises", "It falls", "It doesn't change", "It leans to a higher frequency"),
        why=(
            "",
            "Friction is a fixed force: at a higher level it's a smaller share of the motion's forces and damps "
            "less, so the peak rises.",
            "Friction's equivalent damper, 4F<sub>f</sub>/πΩa, falls as a grows, so the FRF depends on the level: "
            "the peak rises.",
            "Friction changes the damping, not the stiffness: the peak grows taller; it doesn't lean.",
        ),
    )


def _third_harmonic(rng: np.random.Generator) -> Question:
    k3 = pick(rng, (1e6, 2e6, 5e6))
    amp = pick(rng, (2.0, 5.0, 10.0))
    f3 = 0.25 * k3 * (amp / 1000) ** 3
    return Question(
        f"A cubic spring k₃x³ with k₃ = {sig(k3, 2)} N/m³ swings at {sig(amp, 6)} mm amplitude. How large is its force's "
        "third harmonic (the 3X a spectrum shows), in N?",
        f3,
        f"cos³u = ¾ cos u + ¼ cos 3u, so k₃(a cos u)³ has ¼k₃a³ at 3u: ¼ × {sig(k3, 2)} × ({sig(amp, 6)} × 10⁻³)³ = "
        f"{number(f3)} N, a third of its first harmonic. It grows as a³: distortion shows the nonlinearity at a "
        "single level.",
        unit="N",
    )


def _has_jump(osc: Duffing) -> bool:
    return bool(response_curve(osc, 3 * osc.natural_hz).folds)


def _jump_spec(rng: np.random.Generator) -> Question:
    F, k3 = pick(rng, (1.0, 2.0, 3.0)), pick(rng, (5e4, 1e5, 2e5))
    base = Duffing(force=F, cubic=k3)
    lo, hi = 0.01, 50.0
    for _ in range(40):  # the damping at which the folds vanish
        mid = math.sqrt(lo * hi)
        lo, hi = (mid, hi) if _has_jump(base.with_(damping=mid)) else (lo, mid)
    least = hi
    design = rounded(1.2 * least, 3)
    lowest = math.floor(10_000 * response_curve(base.with_(damping=1.4 * least), 3 * base.natural_hz).peak) / 10

    def goal(t: DuffingTrial):
        osc = t.oscillator()
        peak = response_curve(osc, 3 * osc.natural_hz).peak
        jumps = _has_jump(osc)
        return (
            kept("The mass", t.mass, base.mass, "kg"),
            kept("k", t.stiffness, base.stiffness, "N/m"),
            kept("k₃", t.cubic, k3, "N/m³"),
            kept("The drive F", t.force, F, "N"),
            Requirement("Driven, not pumped", MODE_NAMES[MODES.index(t.mode)], t.mode == DRIVE),
            Requirement("No jump: one steady amplitude at every frequency", "jumps" if jumps else "no jump", not jumps),
            at_least("The peak swing", 1000 * peak, lowest, "mm"),
        )

    return Question(
        f"A 1 kg mass on a hardening spring (k = 400 N/m, k₃ = {sig(k3, 6)} N/m³) driven by {sig(F, 6)} N jumps on a sweep. "
        f"Choose its damping so that it doesn't jump at all, but still swings to {number(lowest)} mm or more at its "
        "peak.",
        0,
        f"More damping lowers the peak, so the curve leans less and stops folding over: the folds meet and vanish at "
        f"c ≈ {number(least)} N·s/m. Above that the peak keeps falling, to {number(lowest)} mm at about "
        f"{number(1.4 * least)} N·s/m: c = {number(design)} N·s/m, say.",
        setup=dict(force=F, cubic=k3, damping=1.0),
        goal=goal,
        design=dict(force=F, cubic=k3, damping=design),
    )


PROBLEMS = tuple(
    Problem(key, title, "duffing_page", f"See {page_link('duffing_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("backbone", "The backbone", "harmonic-balance", "Harmonic balance", _backbone),
        ("stiffening", "The cubic's share", "harmonic-balance", "Harmonic balance", _stiffening),
        ("escape", "The escape amplitude", "duffing", "The Duffing oscillator", _escape),
        ("pump-frequency", "Where to pump", "parametric", "Parametric excitation", _pump_frequency),
        ("threshold", "The pump's threshold", "parametric", "Parametric excitation", _threshold),
        ("growth-time", "How fast it grows", "parametric", "Parametric excitation", _growth_time),
        ("settled-swing", "A pumped swing's size", "parametric", "Parametric excitation", _settled_swing),
        ("lean", "Predict: sweeping up", "jump", "The jump", _lean),
        ("hysteresis", "Predict: sweeping back", "jump", "The jump", _hysteresis),
        ("softening", "Predict: a softening spring", "jump", "The jump", _softening),
        ("half-frequency", "Predict: pumped from rest", "parametric", "Parametric excitation", _half_frequency),
        ("jump-spec", "Spec: damping out the jump", "jump", "The jump", _jump_spec),
        ("gap-stiffness", "A gap's stiffness", "describing", "Other force laws", _gap_stiffness),
        ("gap-level", "A gap at a low level", "describing", "Other force laws", _gap_level),
        ("friction-level", "Friction at two levels", "describing", "Other force laws", _friction_level),
        ("third-harmonic", "A cubic spring's 3X", "harmonics", "How good is one harmonic?", _third_harmonic),
    )
)


NOTES_HTML = load_notes("duffing", figures=duffing_figures.FIGURES, presets=trials_html(TRIALS))
