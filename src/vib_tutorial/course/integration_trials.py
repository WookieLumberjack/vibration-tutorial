"""Numerical integration's Things to try, practice problems, tips and notes (#478 item 7).

Its state is `view_models/integration.py`'s `IntegrationTrial`; `native/app/src/integration_page.rs` binds the page's
controls to it and runs it live. A trial is a setup to go back to: the oscillator, the step and the two schemes, let go
from its start at t = 0, and what to look for. Its prediction is asked only once the reader has handled the run (the
app's `TrialBox`, `native/app/src/trials.rs`), about a case they haven't tried.

Working on it: `tests/numbers/test_numbers_integration.py` checks the trials' numbers, `tests/test_practice.py` the problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.integration import TWO_PI, Model, Scheme, spectral
from ..core.practice import Prediction, Problem, Question, Requirement, at_most, kept, number, pick, rounded
from ..view_models.integration import TAB_DAMPING, TAB_PERIOD, TAB_RADIUS, IntegrationTrial
from ..view_models.text import number as sig
from . import integration_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TRIALS = (
    IntegrationTrial(
        "Ten steps a period",
        "1 kg on 400 N/m (3.18 Hz), let go from 10 mm, ten steps a period. Each scheme's mass jumps once a step and "
        "waits for the next, its dots on the trace; the dashed outline is where the mass really is. <then>Neither blows "
        "up, but each gets the period wrong: central difference 1.7 % short, average acceleration 3.2 % long. "
        "Watch them drift off the outline: by ten periods average acceleration is a third of a cycle behind. Pick "
        "RK4 for B: 0.11 % long, but its swing shrinks, by 0.065 % of numerical damping nobody put in.",
        tab=TAB_PERIOD,
    ),
    IntegrationTrial(
        "Central difference's limit",
        "Three steps a period: <m>ωΔt</m> = 2.09, past central difference's limit of <m>ωΔt ≤ 2</m> "
        "(<m>Δt ≤ T/π</m>). <then>Its error grows every step and its mass flies off: it blows up. Drag the step on the "
        "plot to 3.2 steps a period (<m>ωΔt</m> = 1.96) and pluck the mass: stable now, but its period 29 % short. "
        "Average acceleration runs at any step, its period 30 % long.",
        per_period=3.0,
    ),
    IntegrationTrial(
        "One step a period",
        "<m>Δt = T</m>. Average acceleration is unconditionally stable: the amplitude holds at 10 mm, but the motion "
        "it computes has a period 2.5 times too long, nothing like the oscillator's. Linear acceleration needs "
        "<m>ωΔt ≤ 2√3</m> (<m>Δt ≤ 0.55T</m>) and blows up. Stable is not the same as accurate.",
        per_period=1.0,
        scheme_a=Scheme.AVERAGE,
        scheme_b=Scheme.LINEAR,
        predict=Prediction(
            "Δt = T: one step a period. What does the motion Newmark's average acceleration computes do?",
            (
                "It follows the true motion closely",
                "It dies away",
                "It blows up",
                "It keeps its amplitude, its period far too long",
            ),
            3,
            why=(
                "Stable isn't accurate: at one step a period the method can't follow a swing at all, and its period "
                "comes out 2.5 times too long.",
                "Average acceleration adds no numerical damping at any step: the amplitude holds at 10 mm.",
                "That's linear acceleration, which needs Δt ≤ 0.55T. Average acceleration is unconditionally stable.",
                "",
            ),
        ),
    ),
    IntegrationTrial(
        "RK4's numerical damping",
        "Five steps a period. <then>RK4 gets the period nearly right (1.1 % long), but it shrinks the amplitude by 2.2 % a "
        "step: numerical damping of <m>ζ̄</m> = 1.8 %, so after ten periods only 33 % of the swing is left. Average "
        "acceleration keeps the amplitude exactly, its period 12 % long.",
        per_period=5.0,
        scheme_a=Scheme.RK4,
        scheme_b=Scheme.AVERAGE,
        tab=TAB_DAMPING,
    ),
    IntegrationTrial(
        "Explicit Euler, 50 steps a period",
        "Fifty steps a period, which would be plenty for any other scheme. Explicit Euler steps along the tangent, "
        "which always points out of the circle the motion should go round: <then>the amplitude grows by 0.8 % a step, "
        "48 % a period, and in ten periods it's 50 times as big, where the page calls it blown up. Its spectral "
        "radius is above 1 at every <m>Δt</m> for an undamped oscillator.",
        per_period=50.0,
        scheme_a=Scheme.EULER,
        scheme_b=Scheme.CENTRAL,
        predict=Prediction(
            "Explicit Euler at fifty steps a period, plenty for any other scheme. What happens to the swing?",
            (
                "It holds, close to the exact one",
                "It shrinks slowly",
                "It grows, until it blows up",
            ),
            2,
            why=(
                "Euler steps along the tangent, which always points out of the circle the motion goes round: the "
                "amplitude grows by 0.8 % a step, 48 % a period.",
                "Shrinking is RK4's error; explicit Euler's spectral radius is above 1 at every Δt for an undamped "
                "oscillator, so it grows.",
                "",
            ),
        ),
    ),
    IntegrationTrial(
        "A stiff mode beside the slow one",
        "A 0.1 kg mass on a stiff spring hangs from the first: a 1049 Hz mode beside the 3.03 Hz one, as a fine "
        "mesh has. The step is 50 steps per period of the slow mode, which gives the stiff one <m>ωΔt</m> = 43, a "
        "seventh of a step per period. Central difference blows up within 20 ms, although nothing that matters "
        "happens up there. Average acceleration doesn't: what limits an explicit step is the fastest mode in the "
        "model, not the one you want.",
        per_period=50.0,
        stiff_hz=1000.0,
        predict=Prediction(
            "A light mass on a stiff spring adds a 1049 Hz mode beside the 3.03 Hz one. Stepped by central difference"
            " with 50 steps per period of the slow mode, what happens?",
            (
                "It runs, the stiff mode's period wrong",
                "It runs, the stiff mode damped out",
                "It runs, the slow mode accurate",
                "It blows up",
            ),
            3,
            why=(
                "Below ωΔt = 2 it would be; at 43 the stiff mode is unstable and grows every step.",
                "Central difference adds no damping: past its limit of ωΔt = 2 a mode grows every step; it isn't "
                "damped.",
                "An explicit step has to resolve every mode in the model. The stiff one's ωΔt = 43 is far past "
                "central difference's limit of 2, so it blows up whatever the slow mode does.",
                "",
            ),
        ),
    ),
    IntegrationTrial(
        "HHT-α damps what it can't resolve",
        "The same stiff mode. No step this long can follow it: <then>whatever rings up there, average acceleration keeps "
        "forever (<m>ρ</m> = 1 at any step), as noise a real model would show in its stresses. HHT-α with "
        "<m>α</m> = −0.3 has <m>ρ</m> = 0.57 a step at the stiff mode's <m>ωΔt</m> = 43 (the dotted line), so such "
        "noise is gone within a few steps, while the 3.03 Hz mode loses only <m>ζ̄</m> = 0.004 % (the step line): "
        "the readout gives both. That is what finite-element codes use it for.",
        per_period=50.0,
        stiff_hz=1000.0,
        scheme_a=Scheme.AVERAGE,
        scheme_b=Scheme.HHT,
        alpha=-0.3,
        tab=TAB_DAMPING,
        theory=True,
    ),
    IntegrationTrial(
        "The exact update and a sine force",
        "A 1 N sine at 2 Hz from rest, ten steps a period. <then>The first-order-hold update every other page uses is "
        "exact for the oscillator at any <m>Δt</m>; its only error comes from treating the force as straight "
        "between samples: over the first ten periods, at most 1.3 % of the swing. Average acceleration's is 61 %: "
        "the start sets the undamped mass ringing at its natural frequency as well, and its period error puts that "
        "ringing out of phase.",
        x0=0.0,
        force=1.0,
        scheme_a=Scheme.FOH,
        scheme_b=Scheme.AVERAGE,
        tab=TAB_PERIOD,
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _central_limit(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (0.5, 1, 2, 5)), pick(rng, (100, 400, 1000, 2500))
    w = math.sqrt(k / m)
    dt = 2 / w
    return Question(
        f"A {sig(m, 6)} kg mass on a {sig(k, 6)} N/m spring, undamped, stepped by central difference. What is the "
        "longest time step that stays stable?",
        1000 * dt,
        f"Central difference is stable while ωΔt ≤ 2. ω = √(k/m) = {number(w)} rad/s, so Δt ≤ 2/ω = "
        f"{number(1000 * dt)} ms: T/π, with T = {number(1000 * TWO_PI / w)} ms.",
        unit="ms",
        setup=dict(mass=m, stiffness=k, per_period=3.2, scheme_a=Scheme.CENTRAL, tab=TAB_RADIUS),
    )


def _average_period(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (4, 5, 8, 10, 20)))
    O = TWO_PI / n
    error = 100 * spectral(Scheme.AVERAGE, O).period_error
    return Question(
        f"Newmark's average acceleration steps an undamped oscillator with {n} steps a period. By how many percent "
        "does the period it computes come out long?",
        error,
        f"Its amplification matrix turns the motion by θ = 2 arctan(Ω/2) a step, against Ω = ωΔt = 2π/{n} = "
        f"{number(O)}: θ = {number(2 * math.atan(O / 2))}. The period is Ω/θ = {number(1 + error / 100, 4)} times "
        f"the true one, {number(error)} % long. (About Ω²/12 = {number(100 * O * O / 12)} % for small steps.)",
        unit="%",
        tolerance=0.02,
        setup=dict(per_period=float(n), scheme_a=Scheme.AVERAGE, scheme_b=Scheme.CENTRAL, tab=TAB_PERIOD),
    )


def _euler_growth(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (20, 50, 100, 200)))
    O = TWO_PI / n
    growth = 100 * ((1 + O * O) ** (n / 2) - 1)
    return Question(
        f"Explicit Euler steps an undamped oscillator with {n} steps a period. By how many percent does the "
        "amplitude grow over one period?",
        growth,
        f"Its amplification matrix I + AΔt has |λ| = ρ = √(1 + Ω²), Ω = 2π/{n} = {number(O)}: ρ = "
        f"{number(math.sqrt(1 + O * O), 5)} a step, ρ<sup>{n}</sup> = {number(1 + growth / 100, 4)} a period, "
        f"{number(growth)} % up.",
        unit="%",
        tolerance=0.02,
        setup=dict(per_period=float(n), scheme_a=Scheme.EULER, tab=TAB_RADIUS),
    )


def _rk4_damping(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (4, 5, 6, 8, 10)))
    O = TWO_PI / n
    s = spectral(Scheme.RK4, O)
    return Question(
        f"Classical Runge–Kutta (RK4) steps an undamped oscillator with {n} steps a period. What damping ratio does "
        "the motion it computes have?",
        100 * s.damping,
        f"Its amplification matrix is the Taylor series of e<sup>AΔt</sup> to Ω⁴/24, Ω = 2π/{n} = {number(O)}; its "
        f"eigenvalues have ρ = {number(s.radius, 5)} a step, and ζ̄ = −ln ρ / |ln λ| = {number(100 * s.damping)} %: "
        "damping nobody put in.",
        unit="%",
        tolerance=0.03,
        setup=dict(per_period=float(n), scheme_a=Scheme.RK4, tab=TAB_DAMPING),
    )


def _stiff_steps(rng: np.random.Generator) -> Question:
    stiff = pick(rng, (500, 1000, 2000))
    f = Model(stiff_hz=stiff).frequencies_hz()
    slow, fast = rounded(f[0]), rounded(f[-1])
    steps = math.pi * fast / slow
    return Question(
        f"A model's modes are at {number(slow)} Hz and {number(fast)} Hz. Stepped by central difference, how many "
        f"steps per period of the {number(slow)} Hz mode does it need at least to stay stable?",
        steps,
        f"The step has to keep ωΔt ≤ 2 for the fastest mode: Δt ≤ 1/(π × {number(fast)}) = "
        f"{number(1000 / (math.pi * fast))} ms. The slow mode's period is {number(1000 / slow)} ms, so that's "
        f"π × {number(fast)}/{number(slow)} = {number(steps)} steps a period, though nothing that matters happens up "
        "there.",
        unit="steps",
        tolerance=0.02,
        setup=dict(stiff_hz=stiff, per_period=50.0, scheme_a=Scheme.CENTRAL, tab=TAB_RADIUS, theory=True),
    )


def _halve_step(rng: np.random.Generator) -> Question:
    return Question(
        "Central difference with ten steps a period gets the period 1.7 % short. What happens to that error at twenty "
        "steps a period?",
        0,
        "It falls about four times, to 0.41 %: central difference is second order, its period error ≈ −(ωΔt)²/24.",
        choices=("It falls about four times", "It halves", "It stays about the same", "It falls about sixteen times"),
        why=(
            "",
            "Central difference is second order: its period error goes as (ωΔt)², so half the step gives a quarter.",
            "The error depends on the step, as (ωΔt)²/24: half the step, a quarter of the error.",
            "That would be a fourth-order method; central difference is second order.",
        ),
        setup=dict(per_period=20.0, scheme_a=Scheme.CENTRAL, tab=TAB_PERIOD),
        predict=True,
    )


def _one_step(rng: np.random.Generator) -> Question:
    return Question(
        "Newmark's average acceleration steps an undamped oscillator one step a period (Δt = T). What does the motion "
        "it computes do?",
        0,
        "Its amplitude holds (ρ = 1 at any step: unconditionally stable), but its period is 2.5 times too long, "
        "nothing like the oscillator's. Stable is not accurate.",
        choices=(
            "It keeps its amplitude, with the period far too long",
            "It blows up",
            "It dies away",
            "It follows the true motion closely",
        ),
        why=(
            "",
            "Average acceleration is unconditionally stable: ρ = 1 at any step, for an undamped oscillator.",
            "Average acceleration adds no numerical damping: ρ = 1 at any step.",
            "One step a period can't follow a swing: the scheme's period comes out 2.5 times too long. Stable "
            "isn't accurate.",
        ),
        setup=dict(per_period=1.0, scheme_a=Scheme.AVERAGE, scheme_b=Scheme.CENTRAL, tab=TAB_RADIUS),
        predict=True,
    )


def _stiff_explicit(rng: np.random.Generator) -> Question:
    return Question(
        "A light mass on a stiff spring adds a 1049 Hz mode beside the 3.03 Hz one. Stepped by central difference "
        "with 500 steps per period of the slow mode, ten times as fine as the trial's, what happens?",
        0,
        "It still blows up: the stiff mode's ωΔt = 4.3 is past central difference's 2. An explicit step is limited by "
        "the fastest mode in the model; this one needs over 1000 steps a slow period to stay stable.",
        choices=(
            "It blows up",
            "It runs, the slow mode accurate",
            "It runs, the stiff mode damped out",
            "It runs, the stiff mode's period wrong",
        ),
        why=(
            "",
            "The slow mode is well resolved, but an explicit step has to keep every mode stable. The stiff one's "
            "ωΔt = 4.3 is still past central difference's limit of 2.",
            "Central difference adds no damping: past its limit of ωΔt = 2 a mode grows every step; it isn't damped.",
            "Below ωΔt = 2 it would be; at 4.3 the stiff mode is still unstable and grows every step.",
        ),
        setup=dict(per_period=500.0, stiff_hz=1000.0, scheme_a=Scheme.CENTRAL, tab=TAB_RADIUS),
        predict=True,
    )


def _exact_big_step(rng: np.random.Generator) -> Question:
    return Question(
        "The exact (FOH) update steps a free, damped oscillator with two steps a period. How far off are the values "
        "it computes at the steps?",
        0,
        "Not at all, round-off aside: e<sup>AΔt</sup> is the oscillator's own free motion over a step, at any Δt. "
        "Only a force varying between samples brings in an error.",
        choices=("They're exact", "A few percent", "It's unstable at that step", "Its period comes out long"),
        why=(
            "",
            "The exact update is the oscillator's own free motion over a step, e<sup>AΔt</sup>, at any Δt: "
            "nothing is approximated.",
            "e<sup>AΔt</sup> of a damped oscillator shrinks at any step: it can't be unstable.",
            "That's what an approximate scheme such as average acceleration does at a big step; the exact update "
            "has no period error.",
        ),
        setup=dict(per_period=2.0, damping=0.8, scheme_a=Scheme.FOH, scheme_b=Scheme.AVERAGE, tab=TAB_PERIOD),
        predict=True,
    )


def _step_spec(rng: np.random.Generator) -> Question:
    stiff = pick(rng, (500, 1000, 2000))
    worst = pick(rng, (0.5, 1, 2))  # % period error
    steps = np.arange(1, 1000, 0.1)  # a period's steps, on this grid

    def meets(i: int) -> bool:
        return 100 * spectral(Scheme.AVERAGE, TWO_PI / steps[i]).period_error <= worst

    lo, hi = 0, steps.size - 1  # the error falls as the steps grow: bisect for the first that meets it
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if meets(mid) else (mid + 1, hi)
    fewest = float(steps[lo])
    most = math.ceil(1.25 * fewest)

    def goal(t: IntegrationTrial):
        f = t.model().frequencies_hz()
        h = 1 / (f[0] * t.per_period)
        run = t.schemes
        rows = [(s, [spectral(s, TWO_PI * v * h, 0.0, t.alpha) for v in f]) for s in run]
        radius = max(r.radius for _, sp in rows for r in sp)
        errors = [abs(sp[0].period_error) for _, sp in rows]
        error = 100 * max(e if math.isfinite(e) else math.inf for e in errors)
        return (
            kept("Mass", t.mass, 1.0, "kg"),
            kept("Stiffness", t.stiffness, 400.0, "N/m"),
            kept("Stiff mode", t.stiff_hz, stiff, "Hz"),
            Requirement(
                "Stepping schemes, not the exact update",
                " and ".join(dict.fromkeys(s.value for s in run)),
                Scheme.FOH not in run,
            ),
            Requirement(  # ρ to 12 places: an unconditionally stable scheme's is 1 to round-off, either side
                "Both schemes stable at both modes (ρ ≤ 1)", f"ρ = {number(round(radius, 12), 4)}", radius <= 1 + 1e-9
            ),
            at_most("The slow mode's period error", error, worst, "%"),
            at_most("Steps a period", t.per_period, most),
        )

    return Question(
        f"The 1 kg, 400 N/m oscillator has a stiff {sig(stiff, 6)} Hz mode hung from it. Choose the two schemes and "
        f"the step so that both are stable and get the slow mode's period within {sig(worst, 6)} %, with no more "
        f"than {most} steps a period (not the exact update: it's a stand-in for a nonlinear model).",
        0,
        f"An explicit scheme needs ωΔt ≤ 2 or so at the stiff mode, hundreds of steps a period, so both have to be "
        f"implicit. Newmark's average acceleration's period error ≈ (ωΔt)²/12 is under {sig(worst, 6)} % from "
        f"{number(fewest)} steps a period; {most} steps with it in both slots meet the spec (HHT-α, a little "
        "longer, may too).",
        setup=dict(stiff_hz=stiff, per_period=50.0, scheme_a=Scheme.CENTRAL, scheme_b=Scheme.RK4),
        goal=goal,
        design=dict(stiff_hz=stiff, per_period=float(most), scheme_a=Scheme.AVERAGE, scheme_b=Scheme.AVERAGE),
    )


PROBLEMS = tuple(
    Problem(key, title, "integration_page", f"See {page_link('integration_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("central-limit", "Central difference's step", "central", "Central difference", _central_limit),
        ("average-period", "Average acceleration's period", "newmark", "Newmark and HHT-α", _average_period),
        ("euler-growth", "Explicit Euler's growth", "rk4", "Runge–Kutta", _euler_growth),
        ("rk4-damping", "RK4's numerical damping", "rk4", "Runge–Kutta", _rk4_damping),
        ("stiff-steps", "A stiff mode's toll", "central", "Central difference", _stiff_steps),
        ("halve-step", "Predict: half the step", "central", "Central difference", _halve_step),
        ("one-step", "Predict: one step a period", "newmark", "Newmark and HHT-α", _one_step),
        ("stiff-explicit", "Predict: a stiff mode", "central", "Central difference", _stiff_explicit),
        ("exact-big-step", "Predict: the exact update", "exact", "The exact update", _exact_big_step),
        ("step-spec", "Spec: two schemes and a step", "newmark", "Newmark and HHT-α", _step_spec),
    )
)

TIPS = {
    "mass": "<p>The mass m. Changed as it runs, a heavier mass keeps the momentum, a lighter one the speed.</p>",
    "stiffness": "<p>The spring k. Changed as it runs, the step stays the same in seconds, as a code's fixed step "
    "would: a stiffer spring is fewer steps a period.</p>",
    "damping": "<p>The damper c.</p>",
    "stiff": "<p>A second mass, a tenth of the first, hung from it on a spring stiff enough that alone it would "
    "vibrate at this frequency: a mode far above the first, as a fine mesh has. 0: none.</p>",
    "per_period": "<p>The time step, as steps per period of the first mode: Δt = T₁ / this. Drag it on the "
    "spectral plots too.</p>",
    "force": "<p>A sine force F sin 2πft on the first mass. 0: none (the mass let go from 10 mm).</p>",
    "freq": "<p>Its frequency.</p>",
    "scheme": "<p>The scheme this mass is stepped by. A new one starts from where the true motion is now.</p>",
    "alpha": "<p>HHT-α's α, from −1/3 to 0 (0 is the average acceleration scheme): the more negative, the more "
    "it damps motion it can't resolve.</p>",
    "theory": "<p>Draw each scheme's curve from its amplification matrix over the points the runs measured.</p>",
    "clear": "<p>Forget the measured points.</p>",
}
BODY_TIP = (
    "<p>The mass as each scheme steps it: it jumps once a step and waits there for the next. The dashed outline "
    "is where the mass really is (the closed form). Pluck either mass, or drag its grips to change m, k and c as "
    "it runs. With the stiff mode on, the light mass isn't drawn; its mode shows in the trace.</p>"
)
TIME_TIP = (
    "<p>The first mass's displacement: the true motion (the line) and each scheme's steps (dots). Dashed: a change. "
    "A scheme that blows up stops.</p>"
)
ERROR_TIP = "<p>Each scheme's error at its steps, against the true motion.</p>"
SPECTRAL_TIP = (
    "<p>Each point is measured from a run's own steps once it has run ten of them since its last change, at its "
    "Δt/T. Drag the step line to try another Δt; the dotted line is the stiff mode's Δt/T.</p>"
)
STEP_TIP = "<p>The step, as Δt/T of the first mode: drag it.</p>"

NOTES_HTML = load_notes("integration", figures=integration_figures.FIGURES, trials=trials_html(TRIALS))
