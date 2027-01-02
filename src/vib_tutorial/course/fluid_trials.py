"""Fluid–structure's Things to try, practice problems, tips and notes (#478, page standard item 7).

Its state is `view_models/fluid.py`'s `FluidTrial`; `native/app/src/fluid_page.rs` binds the page's controls to it and
runs it live (`view_models/live_fluid.py`). A trial is a setup to go back to: it sets the body, then starts the run its
way (a pluck, a tap on the water, or the drive from rest), and says what to look for. Its prediction is asked only once
the reader has handled the page (the app's `TrialBox`, `native/app/src/trials.rs`), about a case they haven't tried.

Working on it: `tests/test_fluid_view.py` checks the trials' numbers against runs, `tests/test_practice.py` the
problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.added_mass import AIR, WATER, Body, Shape, wet_frequency
from ..core.practice import Prediction, Problem, Question, at_least, at_most, kept, number, pick, rounded
from ..core.sloshing import Tank, den_hartog, peak, slosh_frequency, slosh_mass
from ..view_models.fluid import (
    BREADTH,
    RADIUS,
    STRUCTURE_ZETA,
    TAB_DAMPER,
    TAB_SLOSH,
    TONNE,
    FluidTrial,
)
from ..view_models.live_fluid import DRIVE, TANK_HELD, TANK_ON
from ..view_models.text import number as sig
from . import fluid_structure_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TIPS = {
    "body": "<p>What runs. <b>A cylinder on a spring:</b> a steel rod, across its axis, on a spring and a damper "
    "(a meter of it), in water or air, open or inside a pipe. <b>A tank, held still:</b> its water free to slosh. "
    "<b>A tank on a structure:</b> the same tank on a structure of one mode: a tuned liquid damper.</p>",
    "density": "<p>The cylinder's density (a tube's mass over its outer volume, for a hollow one). Change it as "
    "it rings, or drag the handle on the cylinder: a heavier one is caught at rest, keeping the momentum.</p>",
    "stiffness": "<p>The spring's stiffness, a meter of the cylinder's length.</p>",
    "damping": "<p>The damper's, a meter of the cylinder's length.</p>",
    "fluid": "<p>What the cylinder moves in: water, 1000 kg/m³, or air, 1.21 kg/m³. Switched as it rings, the "
    "momentum of the cylinder and the fluid it carries is kept.</p>",
    "walled": "<p>A still pipe round the cylinder, concentric with it, full of the same fluid.</p>",
    "ratio": "<p>The pipe's radius over the cylinder's, R<sub>o</sub>/R: the gap is R<sub>o</sub> − R. Change it "
    "as it rings.</p>",
    "length": "<p>The tank's length L, along the motion (it's 2 m across).</p>",
    "depth": "<p>The water's depth d. Fill or drain it as it sloshes: the surface's shape is kept.</p>",
    "screens": "<p>How much the screens in the tank damp its sloshing, as a damping ratio: about 0.5 % for a "
    "bare tank.</p>",
    "structure_mass": "<p>The structure's mass in the mode the damper is for (drag the handle on it, too).</p>",
    "structure_hz": "<p>The structure's natural frequency without its water (its damping is 1 %).</p>",
    "mode": "<p>What acts on the structure: nothing (pluck it, or tap the water), or a force of 2 kN, F cos φ, φ "
    "turning at f.</p>",
    "freq": "<p>The drive's frequency f. Changed as it runs, the phase carries on; hold it until the swing settles, "
    "and a point lands on the Damper tab.</p>",
    "theory": "<p>Draw the theory under the points: Fritz's added mass and the frequency it gives; the sloshing "
    "frequency against depth; the structure's response with the tank and without its water, and Den Hartog's "
    "peak.</p>",
}

STRIP_TIP = (
    "<p>The cylinder's or the structure's displacement, or the water's surface at the far wall when the tank is "
    "held, the last 20 s. A dashed line marks a change: the motion carries on through it. Paused, drag the line at "
    "the end back to see it then.</p>"
)
FORCES_TIP = (
    "<p>The forces on the cylinder now: its spring's kx, its damper's cẋ and the fluid's push, −m<sub>a</sub>ẍ, "
    "always against its acceleration. On the structure: its spring's and damper's, the water's pull on the tank's "
    "walls as it sloshes, and the drive's. On the held tank, the water's pull and what holds it still. Dashed, "
    "their sum.</p>"
)
ADDED_TIP = (
    "<p>Each pluck lands a point once it has rung four times: its added mass m<sub>a</sub> = k/ω² − m over "
    "ρ<sub>f</sub>πR², the added-mass coefficient C<sub>a</sub>, against the cylinder's radius over the pipe's "
    "(0: open fluid). <i>Show the theory</i> draws Fritz's (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²).</p>"
)
RATIO_TIP = (
    "<p>Each pluck's frequency over the one its spring would give it in vacuum, against the cylinder's density over "
    "the fluid's (filled: at the pipe now). The theory: 1/√(1 + C<sub>a</sub>ρ<sub>f</sub>/ρ<sub>s</sub>).</p>"
)
SLOSH_TIP = (
    "<p>Each tap lands its slosh frequency against the water's depth (filled: this tank's length). The theory: "
    "ω² = gκ tanh κd with κ = π/L, the shallow water's √(gd)/2L (dashed) and the deep water's √(gπ/L)/2π "
    "(dotted).</p>"
)
DAMPER_TIP = (
    "<p>The structure's swing over its static deflection F/k<sub>s</sub>, built by hand: hold a frequency until "
    "the swing settles and its point lands (filled; hollow, from before a change). The theory: the response with "
    "the tank sloshing, without its water, and Den Hartog's best peak for this much sloshing water.</p>"
)

TRIALS = (
    FluidTrial(
        "A cylinder in water",
        "A steel cylinder 50 mm in radius, 61.7 kg a meter, on a spring that would ring it at 2.03 Hz in vacuum. "
        "<then>In water it rings at 1.91 Hz. The water round it moves too (its streamlines, faded as it slows), and "
        "its kinetic energy is ½<m>m<sub>a</sub>ẋ</m>² with <m>m<sub>a</sub></m> = <m>ρπR</m>² = 7.85 kg a "
        "meter, the water it displaces (<m>C<sub>a</sub></m> = 1). On its free body, the water's push is "
        "−<m>m<sub>a</sub>ẍ</m>: always against the acceleration, as more mass would be.",
        pluck_mm=20.0,
    ),
    FluidTrial(
        "In air",
        "The same cylinder in air, 1.21 kg/m³. <then><m>C<sub>a</sub></m> is still 1, but <m>m<sub>a</sub></m> is "
        "9.50 g a meter, 1/6500 of the steel, and it rings at 2.03 Hz, 0.0077 % below vacuum. Added mass "
        "matters in water, and in air only for light structures (panels, membranes, balloons).",
        fluid=AIR,
        pluck_mm=20.0,
    ),
    FluidTrial(
        "A light body",
        "At 500 kg/m³, half the water's density (a float, or a thin tube): <then>its 3.93 kg a meter carries "
        "7.85 kg of water, twice its own, and it rings at 4.64 Hz against 8.03 Hz in vacuum, 0.577 of it. "
        "The fall depends only on the densities' ratio (the lower plot).",
        density=500.0,
        pluck_mm=20.0,
    ),
    FluidTrial(
        "Close the gap",
        "Inside a pipe 1.05 times its radius, a gap of 2.5 mm: the water it pushes has to squeeze round it "
        "through the gap, about 20 times as fast as it moves. <m>C<sub>a</sub></m> = (<m>R<sub>o</sub></m>² + "
        "<m>R</m>²)/(<m>R<sub>o</sub></m>² − <m>R</m>²) = 20.5 (Fritz), so <m>m<sub>a</sub></m> = 161 kg a "
        "meter, 2.6 times the steel, and it rings at 1.07 Hz. Change the gap as it rings: the momentum of the "
        "cylinder and its water is kept, so it slows as the gap closes.",
        walled=True,
        ratio=1.05,
        pluck_mm=1.0,
        predict=Prediction(
            "The cylinder inside a pipe only 1.05 times its radius, a 2.5 mm gap full of water. Against the open "
            "water, its frequency…",
            ("rises: the wall stiffens the water", "stays the same", "falls, a little", "falls, by about half"),
            3,
            ordered=True,
            why=(
                "The wall adds no stiffness: it makes the water squeeze through the gap, fast, and that's mass.",
                "The water has to get round it through the gap, about 20 times as fast as it moves: its added "
                "mass grows 20-fold.",
                "More than a little: the added mass grows 20-fold, to 2.6 times the steel, and the frequency "
                "falls from 1.91 Hz to 1.07 Hz.",
                "",
            ),
        ),
    ),
    FluidTrial(
        "Sloshing in a tank",
        "A tank 2 m long, filled to 0.4 m and held still. <then>Tapped, its surface tilts one way and the other at "
        "<m>ω</m>² = <m>gκ</m> tanh <m>κd</m> with <m>κ</m> = π/<m>L</m>: 0.466 Hz. Of the 1600 kg of water, "
        "1149 kg sloshes in this first mode; the rest moves with the tank. Its pull on the walls is the free "
        "body's.",
        body=TANK_HELD,
        tap_mm=20.0,
        tab=TAB_SLOSH,
    ),
    FluidTrial(
        "Shallow, then deep",
        "Filled to 5 cm: a long wave, running at √(<m>gd</m>) from wall to wall and back, 0.175 Hz, just as "
        "√(<m>gd</m>)/2<m>L</m> says. Now fill it as it sloshes, to 2 m: the frequency rises, but only to "
        "0.624 Hz, nearly the deep water's √(<m>gπ</m>/<m>L</m>)/2π = 0.625 Hz. The mode's flow dies away within "
        "about <m>L</m>/π of the surface, "
        "and the water below it stops mattering.",
        body=TANK_HELD,
        depth=0.05,
        tap_mm=10.0,
        tab=TAB_SLOSH,
        predict=Prediction(
            "The 2 m tank filled to 2 m, forty times as deep as 5 cm. Its sloshing frequency…",
            ("rises √40 times, as √(gd) would", "rises, but much less", "stays the same", "falls"),
            1,
            why=(
                "√(gd) is the speed of waves long against the depth. At 2 m deep the first mode's flow dies away "
                "within L/π of the surface, and the depth stops mattering: it rises 3.6 times, not 6.3.",
                "",
                "More depth lets the wave run faster, up to a point: it rises from 0.175 Hz to 0.624 Hz.",
                "More water below the surface doesn't slow the sloshing: the first mode's flow keeps near the "
                "surface, and a deeper wave runs faster.",
            ),
        ),
    ),
    FluidTrial(
        "A tuned liquid damper",
        "A 20 t structure at 0.5 Hz with 1 % damping carries the tank, its water sloshing at 0.466 Hz through "
        "screens that damp it at 13 %. Driven at 0.5 Hz, where it would swing 50.0 times F/<m>k<sub>s</sub></m> "
        "without its water, <then>it settles at 4.88 times: the first sloshing mass, 1149 kg (<m>μ</m> = 0.0562), is a "
        "tuned mass damper. Hold other frequencies to build its response (speed the run up), and show the theory.",
        body=TANK_ON,
        mode=DRIVE,
        tab=TAB_DAMPER,
    ),
    FluidTrial(
        "The tank filled to 0.25 m",
        "The tank filled to 0.25 m only: its slosh falls to 0.382 Hz, too far below the structure's, and at "
        "0.5 Hz the structure swings 16.3 times F/<m>k<sub>s</sub></m>. A liquid damper is tuned by its depth.",
        body=TANK_ON,
        depth=0.25,
        mode=DRIVE,
        tab=TAB_DAMPER,
        predict=Prediction(
            "The tank filled to 0.25 m instead of 0.4 m, still driven at 0.5 Hz. The structure swings…",
            ("less: it carries less water", "about as much", "more: the damper is out of tune"),
            2,
            ordered=True,
            why=(
                "Less water is less to carry, but the damper works by sloshing against the structure, and at "
                "0.25 m it sloshes at 0.382 Hz, too slow to take the 0.5 Hz swing.",
                "The depth tunes it: at 0.25 m it sloshes at 0.382 Hz, and the swing at 0.5 Hz is three times "
                "the tuned tank's.",
                "",
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _sphere(rng: np.random.Generator) -> Question:
    r = pick(rng, (20, 50, 100, 200))  # mm
    rho = pick(rng, (1000, 1025, 850))
    body = Body(Shape.SPHERE, r / 1000, fluid=rho)
    return Question(
        f"A sphere {sig(r, 6)} mm in radius moves through a liquid of density {sig(rho, 6)} kg/m³. What is its "
        "added mass?",
        body.added_mass,
        f"m<sub>a</sub> = ½ρ<sub>f</sub>(4/3)πR³ = ½ × {sig(rho, 6)} × (4/3)π × {sig(r / 1000, 6)}³ = "
        f"{number(body.added_mass)} kg: half the liquid it displaces.",
        unit="kg",
    )


def _cylinder(rng: np.random.Generator) -> Question:
    r = pick(rng, (10, 20, 25, 50))
    rho_s = pick(rng, (2700, 7850, 1500))
    f = pick(rng, (10, 20, 50))
    body = Body(Shape.CYLINDER, r / 1000, rho_s, WATER)
    wet = wet_frequency(f, body.mass, body.added_mass)
    return Question(
        f"A solid cylinder {sig(r, 6)} mm in radius, density {sig(rho_s, 6)} kg/m³, vibrates across its axis on "
        f"springs at {sig(f, 6)} Hz in vacuum. What is its natural frequency in water (1000 kg/m³)?",
        wet,
        f"Per meter, m<sub>s</sub> = ρ<sub>s</sub>πR² = {number(body.mass)} kg and m<sub>a</sub> = ρ<sub>f</sub>πR² "
        f"= {number(body.added_mass)} kg, so f = {sig(f, 6)} √(m<sub>s</sub>/(m<sub>s</sub> + m<sub>a</sub>)) = "
        f"{sig(f, 6)} √({sig(rho_s, 6)}/{sig(rho_s + 1000, 6)}) = {number(wet)} Hz: only the densities matter.",
        unit="Hz",
        setup=dict(density=float(rho_s)),
    )


def _confined(rng: np.random.Generator) -> Question:
    r = pick(rng, (1.1, 1.2, 1.5, 2))
    c = Body(Shape.CYLINDER, 1.0, outer=r).coefficient
    return Question(
        f"A cylinder vibrates inside a concentric pipe whose radius is {sig(r, 6)} times its own, the gap full of "
        "water. What is its added-mass coefficient C<sub>a</sub> = m<sub>a</sub>/ρπR²?",
        c,
        f"C<sub>a</sub> = (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²) = ({sig(r, 6)}² + 1)/({sig(r, 6)}² − 1) = "
        f"{number(c)}.",
        setup=dict(walled=True, ratio=float(r)),
    )


def _plate(rng: np.random.Generator) -> Question:
    f = pick(rng, (40, 66.6, 120, 250))
    beta = pick(rng, (0.5, 2, 4, 8.4))
    wet = f / math.sqrt(1 + beta)
    return Question(
        f"A plate mode at {sig(f, 6)} Hz in air has an AVMI factor β = {sig(beta, 6)} in water. What is its "
        "frequency in water?",
        wet,
        f"f<sub>wet</sub> = f<sub>dry</sub>/√(1 + β) = {sig(f, 6)}/√{sig(1 + beta, 6)} = {number(wet)} Hz.",
        unit="Hz",
    )


def _gap(rng: np.random.Generator) -> Question:
    return Question(
        "A tube vibrates inside a pipe full of water. The pipe is made smaller, closing the gap. What happens to "
        "the tube's natural frequency?",
        0,
        "It falls: the water has to squeeze through the gap to get round the tube, faster the narrower it is, and "
        "the added mass, (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²) times ρπR², grows without bound as the gap "
        "closes.",
        choices=("It falls", "It rises", "It stays the same", "It rises, then falls"),
        why=(
            "",
            "The wall adds no stiffness; it forces the water through the gap faster, adding mass, so the frequency "
            "falls.",
            "The added mass, (R<sub>o</sub>² + R²)/(R<sub>o</sub>² − R²) times ρπR², grows as the gap closes: the "
            "frequency falls.",
            "The added mass only grows as the gap closes, without bound: the frequency only falls.",
        ),
        setup=dict(walled=True, ratio=1.05),
        predict=True,
    )


def _thicker(rng: np.random.Generator) -> Question:
    return Question(
        "A steel plate in water is made twice as thick. What happens to its fundamental mode's AVMI factor β?",
        1,
        "It halves: the water's added mass depends on the mode's shape and the plate's size, not its thickness, "
        "while the plate's modal mass ρ<sub>p</sub>hab/4 doubles.",
        choices=("It doubles", "It halves", "It stays the same", "It falls by 8"),
        why=(
            "β is the water's added mass over the plate's own. The plate's doubles with its thickness while the "
            "water's stays, so β halves.",
            "",
            "The water's added mass depends on the mode's shape and the plate's size, not its thickness; the "
            "plate's own mass doubles.",
            "That's the stiffness, which goes as h³. β compares masses: the water's stays, the plate's doubles.",
        ),
        setup=dict(),  # the page has no plate: as it is
        predict=True,
    )


def _wet_hz(t: FluidTrial) -> float:
    return t.params().wet_hz


def _pipe_spec(rng: np.random.Generator) -> Question:
    ratio = pick(rng, (1.3, 1.5, 2))  # the design
    design = FluidTrial("", "", walled=True, ratio=float(ratio))
    need = rounded(_wet_hz(design) * 0.995, 3)
    dry = design.params().dry_hz

    def goal(t: FluidTrial):
        return (
            kept("Density", t.density, 7850.0, "kg/m³"),
            kept("Stiffness", t.stiffness, 1e4, "N/m"),
            kept("Fluid", t.fluid, WATER, "kg/m³"),
            at_least("Wet frequency", _wet_hz(t), need, "Hz"),
        )

    return Question(
        f"A steel rod {sig(1000 * RADIUS)} mm in radius runs inside a water-filled pipe, on supports that give it "
        f"{number(dry, 3)} Hz in vacuum. Its natural frequency in the pipe must stay at or above {number(need, 3)} "
        "Hz. How small can the pipe be? Set its radius (R<sub>o</sub>/R).",
        0,
        f"The frequency rises as the gap opens and the added mass falls toward the open water's ρπR². With "
        f"R<sub>o</sub>/R = {sig(ratio, 6)}, C<sub>a</sub> = {number(design.params().coefficient)} and the rod runs "
        f"at {number(_wet_hz(design))} Hz.",
        setup=dict(walled=True, ratio=1.05),
        goal=goal,
        design=dict(walled=True, ratio=float(ratio)),
    )


def _slosh(rng: np.random.Generator) -> Question:
    L = pick(rng, (0.5, 1.0, 2.0, 4.0))
    h = pick(rng, (0.1, 0.2, 0.5, 1.0))
    tank = Tank(L, h)
    k = math.pi / L
    f = slosh_frequency(tank, 1)
    return Question(
        f"A rectangular tank {sig(L, 6)} m long is filled with water to {sig(h, 6)} m. What is the frequency of its "
        "first sloshing mode, along its length?",
        f,
        f"κ = π/L = {number(k)} /m, ω² = gκ tanh(κd) = 9.81 × {number(k)} × tanh({number(k * h)}), so f = "
        f"{number(f)} Hz.",
        unit="Hz",
        setup=dict(body=TANK_HELD, length=float(L), depth=float(h), tab=TAB_SLOSH),
    )


def _slosh_mass(rng: np.random.Generator) -> Question:
    L = pick(rng, (1.0, 2.0, 3.0))
    h = pick(rng, (0.2, 0.5, 1.0))
    B = pick(rng, (0.5, 1.0, 2.0))
    tank = Tank(L, h, B)
    m1 = float(slosh_mass(tank, 1))
    return Question(
        f"A tank {sig(L, 6)} m long and {sig(B, 6)} m wide is filled with water to {sig(h, 6)} m. In the "
        "spring–mass analog for a sideways motion along its length, what is the first sloshing mass?",
        m1,
        f"m<sub>L</sub> = ρLBd = {number(tank.liquid_mass)} kg, and m<sub>1</sub> = m<sub>L</sub> 8 tanh(πd/L)"
        f"/(π³d/L) = {number(tank.liquid_mass)} × 8 tanh({number(math.pi * h / L)})/(π³ × {number(h / L)}) = "
        f"{number(m1)} kg.",
        unit="kg",
        setup=dict(body=TANK_HELD, length=float(L), depth=float(h), tab=TAB_SLOSH),
    )


def _tuning(rng: np.random.Generator) -> Question:
    f = pick(rng, (0.2, 0.5, 1.0, 2.0))
    mu = pick(rng, (0.01, 0.02, 0.05, 0.1))
    fd = f / (1 + mu)
    return Question(
        f"A structure's mode at {sig(f, 6)} Hz gets a tuned liquid damper whose sloshing mass is μ = {sig(mu, 6)} of "
        "the structure's. By Den Hartog's rule, what should the damper's sloshing frequency be?",
        fd,
        f"f<sub>d</sub> = f<sub>s</sub>/(1 + μ) = {sig(f, 6)}/{sig(1 + mu, 6)} = {number(fd)} Hz, a little below "
        "the structure's.",
        unit="Hz",
        setup=dict(body=TANK_ON, tab=TAB_DAMPER),
    )


def _tanks(rng: np.random.Generator) -> Question:
    count = int(pick(rng, (2, 4, 6)))
    m1 = pick(rng, (500, 800, 1200))  # kg, each tank's first sloshing mass
    rest = pick(rng, (20, 40))  # t, the structure and the water that doesn't slosh
    mu = count * m1 / (rest * TONNE)
    top = den_hartog(mu)[2]
    return Question(
        f"A structure carries {count} identical liquid dampers, each with a first sloshing mass of {sig(m1, 6)} kg; "
        f"the structure and the water that doesn't slosh are {sig(rest, 6)} t. Tuned and damped as Den Hartog "
        "says, what is the structure's peak response over its static deflection?",
        top,
        f"μ = {count} × {sig(m1, 6)}/{sig(rest * TONNE, 6)} = {number(mu)}, and the peak is √(1 + 2/μ) = "
        f"{number(top)}: more tanks, a lower peak.",
        setup=dict(body=TANK_ON, tab=TAB_DAMPER),
    )


def _deeper(rng: np.random.Generator) -> Question:
    return Question(
        "A tank 1 m long is filled with water to 2 m. More water is added, to 3 m. What happens to its first "
        "sloshing frequency?",
        2,
        "It stays the same: the mode's flow dies away as e<sup>κz</sup> below the surface, within about L/π, and "
        "tanh(κd) is already 1. Only the water that moves with the tank grows.",
        choices=("It rises", "It falls", "It stays the same", "It falls by √(2/3)"),
        why=(
            "The first mode's flow dies away within about L/π below the surface; at 2 m deep tanh(κd) is already "
            "1, so more water below adds nothing.",
            "The frequency doesn't depend on the depth once it's deeper than about L/π: tanh(κd) is already 1.",
            "",
            "That would hold if the depth mattered all the way down; at 2 m the mode's flow never reaches the bottom.",
        ),
        setup=dict(body=TANK_HELD, length=1.0, depth=2.0, tab=TAB_SLOSH),
        predict=True,
    )


def _even(rng: np.random.Generator) -> Question:
    return Question(
        "A tank is shaken sideways, along its length, at the frequency of its second sloshing mode. How much does "
        "the water slosh?",
        0,
        "Hardly at all: the second mode is symmetric (the surface rises at both walls together), and a sideways "
        "shake pushes the walls the same way, so it does no work on that mode. Its analog mass is 0.",
        choices=("Hardly at all", "A lot: it's at resonance", "As much as at the first mode", "Twice as much"),
        why=(
            "",
            "At resonance only if the shake does work on the mode. The second mode is symmetric, and a sideways "
            "shake pushes the walls the same way: its analog mass is 0.",
            "The first mode is antisymmetric and takes the shake's work; the second, symmetric, takes none.",
            "A sideways shake does no work on the symmetric second mode: its analog mass is 0.",
        ),
        setup=dict(body=TANK_HELD, tab=TAB_SLOSH),
        predict=True,
    )


def _peak(t: FluidTrial) -> float:
    p = t.params()
    return peak(p.structure(), p.damper())


def _damper_spec(rng: np.random.Generator) -> Question:
    zeta = pick(rng, (5.0, 8.0, 10.0))  # the design, %
    design = FluidTrial("", "", body=TANK_ON, screens=zeta)
    need = rounded(_peak(design) * 1.01, 3)

    def goal(t: FluidTrial):
        return (
            kept("Structure's mass", t.structure_mass, 20.0, "t"),
            kept("Structure's frequency", t.structure_hz, 0.5, "Hz"),
            kept("Tank length", t.length, 2.0, "m"),
            kept("Depth", t.depth, 0.4, "m"),
            at_most("Peak |X|k/F", _peak(t), need),
        )

    return Question(
        f"A 20 t structure at 0.5 Hz ({sig(100 * STRUCTURE_ZETA)} % damping) carries a tank of water 2 m by "
        f"{sig(BREADTH)} m, filled to 0.4 m to tune its sloshing. Bare, the water damps itself at 0.5 %. Screens in "
        f"the tank add damping: how much is needed to keep the structure's peak response at or below "
        f"{number(need, 3)} times its static deflection? Set the screens' ζ<sub>d</sub>.",
        0,
        f"The peak falls as ζ<sub>d</sub> rises toward Den Hartog's optimum, about 13 % here. ζ<sub>d</sub> = "
        f"{sig(zeta, 6)} % gives {number(_peak(design))}.",
        setup=dict(body=TANK_ON, screens=0.5, tab=TAB_DAMPER),
        goal=goal,
        design=dict(body=TANK_ON, screens=float(zeta), tab=TAB_DAMPER),
    )


PROBLEMS = tuple(
    Problem(key, title, "fluid_page", f"See {page_link('fluid_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("sphere", "A sphere's added mass", "added-mass", "Added mass", _sphere),
        ("cylinder", "A cylinder in water", "wet", "Wet and dry", _cylinder),
        ("confined", "A cylinder in a pipe", "confined", "Confined fluid", _confined),
        ("plate", "A plate mode in water", "plates", "A plate in water", _plate),
        ("gap", "Predict: a narrower pipe", "confined", "Confined fluid", _gap),
        ("thicker", "Predict: a thicker plate", "plates", "A plate in water", _thicker),
        ("pipe-spec", "Spec: a rod in a pipe", "confined", "Confined fluid", _pipe_spec),
        ("slosh", "A tank's sloshing frequency", "sloshing", "Sloshing", _slosh),
        ("slosh-mass", "A sloshing mass", "analogue", "The spring–mass analog", _slosh_mass),
        ("tuning", "Tuning a liquid damper", "damper", "A tuned liquid damper", _tuning),
        ("tanks", "Several tanks", "damper", "A tuned liquid damper", _tanks),
        ("deeper", "Predict: a deeper tank", "sloshing", "Sloshing", _deeper),
        ("even", "Predict: the second mode", "analogue", "The spring–mass analog", _even),
        ("damper-spec", "Spec: a liquid damper's screens", "damper", "A tuned liquid damper", _damper_spec),
    )
)

NOTES_HTML = load_notes("fluid_structure", figures=fluid_structure_figures.FIGURES, trials=trials_html(TRIALS))
