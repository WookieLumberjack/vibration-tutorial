"""Rigid body on mounts' Things to try, practice problems, tips and notes, without Qt (#478 item 7).

Its state is `view_models/mounts.py`'s `MountsTrial`; `gui/rigid_mounts.py` binds the page's controls to it and runs
it live. A trial is a setup to go back to: it sets the box, its mounts and its disc, and either lets the box go in
one of its modes (`release`, the disc still), starts it at its speed from rest or runs it up (`start`), and says
what to look for. Its prediction is asked only once the reader has handled the box
(`lesson.TrialBox(ask_after_play=True)`), about a case they haven't tried.

Working on it: `tests/numbers/test_numbers_rigid_mounts.py` checks the trials' numbers, `tests/test_practice.py` the problems,
`tests/test_qt_free.py` that this loads no Qt.
"""

from __future__ import annotations

import math

import numpy as np
import scipy.optimize

from ..core.practice import Prediction, Problem, Question, Requirement, kept, number, pick
from ..core.rigid_mounts import TWO_PI, Body, Excitation, Layout, spectrum
from ..view_models.mounts import (
    START_RUN,
    START_RUN_UP,
    TAB_CENTRE,
    TAB_FORCE,
    Against,
    MountsTrial,
    drive,
    focus_tilt,
    layout,
)
from ..view_models.text import number as sig
from . import mounts_figures
from .links import load_notes, page_link
from .trials_text import trials_html

FOCUS = round(focus_tilt(MountsTrial("", "", drop=0.08)), 2)  # the focalized trial's tilt, as its box shows it

TRIALS = (
    MountsTrial(
        "Level with the center of mass: six pure modes",
        "A 20 kg box 0.6 × 0.5 × 0.6 m on four mounts of 50 kN/m (12.5 across) level with its center of mass, let "
        "go in its bounce, the disc still. Every mode is pure, all its kinetic energy in one coordinate (the table): "
        "<m>x</m> and <m>y</m> at 7.96 Hz (<m>√(4k<sub>s</sub>/m)/2π</m>), roll 8.47, yaw 9.79, bounce 15.9 "
        "(<m>√(4k<sub>a</sub>/m)/2π</m>) and pitch 16.2 Hz. Let go in its bounce, it only bounces; click another row "
        "and it swings in that mode alone.",
        rpm=0.0,
        release=4,
    ),
    MountsTrial(
        "Mounts below the center of mass",
        "The same mounts 80 mm below the center of mass, let go in the lowest mode. Pushed sideways at the mounts, "
        "the box also rolls, so sway and roll share two modes: 6.90 Hz (<m>y</m> 67 %, roll 33 %), the box rocking about "
        "a point below it, and 9.77 Hz (roll 67 %, <m>y</m> 33 %), rocking about a point above. Fore-and-aft and pitch "
        "couple too, but hardly (99 %): their frequencies are far apart. Drag the mounts' depth (the grip under a "
        "mount) and the Frequencies tab draws where the modes go.",
        drop=0.08,
        rpm=0.0,
        release=0,
        predict=Prediction(
            "The same mounts moved 80 mm below the box's center of mass. Which of its six modes couple?",
            (
                "None: they stay pure",
                "Sway with yaw",
                "Bounce with pitch",
                "Sway with roll, and fore-and-aft with pitch",
            ),
            3,
            why=(
                "Below the center of mass the mounts' shear turns the box: a sideways push now rolls it, and a "
                "fore-and-aft one pitches it.",
                "Sway and yaw couple when the mounts sit unevenly about the vertical through the center of mass. "
                "Lowering them puts their shear below it instead.",
                "Bounce and pitch couple when the mounts sit unevenly fore and aft. Lowering them keeps them even, and "
                "the vertical forces still act through the center of mass.",
                "",
            ),
        ),
    ),
    MountsTrial(
        "Tilted to the focus: decoupled again",
        f"Each mount leaning {sig(FOCUS, 6)}° toward the middle, the pair's lines of action meet above them, and the "
        "roll plane's elastic center, <m>s<sub>y</sub>(k<sub>a</sub> − k<sub>s</sub>) sin β cos β/(k<sub>a</sub> "
        "sin<sup>2</sup>β + k<sub>s</sub> cos<sup>2</sup>β)</m> above the mounts, rises the 80 mm to the center of mass: "
        "sway and roll are pure again (roll 7.56 Hz, <m>y</m> 8.91 Hz). That's a focalized mount system. The tilt is in "
        "the roll plane only, so the pitch plane's center stays at the mounts: no single elastic center now.",
        drop=0.08,
        tilt=FOCUS,
        rpm=0.0,
        release=0,
        against=Against.TILT,
        tab=TAB_CENTRE,
    ),
    MountsTrial(
        "Center of mass off-center",
        "The mounts level again, but the center of mass 80 mm ahead of their middle: a weight pushes the rear "
        "mounts less than the front, so bounce and pitch couple, 13.7 Hz (<m>z</m> 61 %, pitch 39 %) and 18.9 Hz, and "
        "so do sway and yaw, 7.30 Hz (<m>y</m> 83 %, yaw 17 %) and 10.7 Hz. Let go in the lower bounce, the box "
        "bounces and pitches together. The elastic center is 80 mm behind the center of mass, under the mounts' "
        "middle: the cure is to move the mounts, or stiffen the ones that carry more.",
        offset=0.08,
        rpm=0.0,
        release=4,
        against=Against.OFFSET,
        predict=Prediction(
            "The mounts level again, but the center of mass 80 mm ahead of their middle. Which modes couple?",
            (
                "None: they stay pure",
                "Fore-and-aft with pitch",
                "Sway with roll",
                "Bounce with pitch, and sway with yaw",
            ),
            3,
            why=(
                "With the mounts uneven fore and aft, a vertical force through the center of mass loads the front "
                "and rear differently, and pitches the box.",
                "Fore-and-aft and pitch couple when the mounts sit above or below the center of mass; moving it "
                "forward keeps them level with it.",
                "Sway and roll couple when the mounts sit above or below the center of mass; moving it forward keeps "
                "them level with it.",
                "",
            ),
        ),
    ),
    MountsTrial(
        "Run up through the modes",
        "The disc's 2 kg·mm of unbalance, 100 mm ahead of the center of mass and 100 mm up, run up from standstill to "
        "3000 rpm over 8 s: the Floor force tab builds each turn's largest force on the floor against the speed. It "
        "rises through the modes and peaks near the bounce. Run steadily at the bounce, 957 rpm (15.9 Hz), 20.1 N of "
        "unbalance would put 201 N through the floor, 10.0 times as much (about <m>1/2ζ</m>, the mounts' <m>ζ</m> = "
        "0.05: <i>Show the theory</i> draws it); run through in 8 s, the box hasn't time to build up, and the peak "
        "comes lower and a little later. By 3000 rpm the load turns three times faster than the stiffest mode, and "
        "the box's inertia carries it: 23.3 N of 197 N, 11.8 %, reaches the floor.",
        rpm=3000.0,
        ramp=8.0,
        start=START_RUN_UP,
        tab=TAB_FORCE,
    ),
    MountsTrial(
        "A firing torque",
        "A torque about the disc's axis (<m>x</m>), twice a turn at 1500 rpm (50 Hz), on the level mounts: it drives the "
        "roll mode and nothing else (the table's <i>driven</i> column), so the box only rolls. That is what "
        "decoupling buys. Lower the mounts as it runs: roll now shares two modes with sway, both driven, and the box "
        "sways as it rolls.",
        excitation=Excitation.TORQUE,
        start=START_RUN,
        tab=TAB_FORCE,
        predict=Prediction(
            "A torque about the crank (along x), twice a turn, on the level mounts. Which modes does it drive?",
            (
                "Bounce and pitch",
                "All six",
                "Roll and sway",
                "Roll alone",
            ),
            3,
            why=(
                "A torque about x turns the block about x, which is roll; the bounce and pitch shapes don't turn "
                "about x.",
                "With pure modes only the roll mode's shape turns about x, so only its modal force φᵀQ isn't zero.",
                "Roll couples with sway only when the mounts sit above or below the center of mass; these are level "
                "with it, so the modes are pure.",
                "",
            ),
        ),
    ),
    MountsTrial(
        "A tilted crank: the torque roll axis",
        "A box 0.8 m long with its crank tilted 20° up from <m>x</m> (its disc's inertia set to zero, so its spin "
        "couples nothing). A free body under a torque about <m>n</m> turns about <m>I<sup>−1</sup>n</m>, not <m>n</m>: "
        "here 14.0° up (<m>tan γ' = (I<sub>xx</sub>/I<sub>zz</sub>) tan γ</m>), the torque roll axis (green in the 3D "
        "view; dashed, the crank). The torque now drives yaw as well as roll (0.30 of it). Engine mounts are aimed at "
        "this axis, so that the firing torque drives one mode about it.",
        excitation=Excitation.TORQUE,
        length=0.8,
        crank=20.0,
        spin_inertia=0.0,
        start=START_RUN,
    ),
    MountsTrial(
        "The disc's spin: pitch and yaw split",
        "The level box with its disc (<m>J<sub>p</sub></m> = 0.1 kg·m², along <m>x</m>) balanced and spinning at "
        "3000 rpm, let go in its pitch. The disc's angular momentum, <m>J<sub>p</sub>Ω</m> along <m>x</m>, tips as the box pitches, "
        "and that takes a moment about <m>z</m>: pitch and yaw couple, and the box whirls, its pitch and yaw a "
        "quarter-turn apart. Spinning, their frequencies move apart, yaw down from 9.79 to 9.27 Hz and pitch up from "
        "16.2 to 17.2 Hz; the Frequencies tab draws them against the speed. Bounce, sway and roll, about the disc's "
        "own axis or along it, don't feel it.",
        unbalance=0.0,
        rpm=3000.0,
        release=5,
        against=Against.SPEED,
        curves=True,
        predict=Prediction(
            "The box's disc spins, balanced, along x. How do the pitch and yaw modes' frequencies change as it "
            "speeds up?",
            (
                "Both rise",
                "They don't: the disc is balanced",
                "One rises and the other falls",
                "Both fall",
            ),
            2,
            why=(
                "The spin stiffens nothing: it couples pitch and yaw, and a coupling pushes the two frequencies apart.",
                "Balanced, it pushes nothing, but its spin's angular momentum still tips as the box turns, and that "
                "takes a moment.",
                "",
                "The spin takes no stiffness away: it couples pitch and yaw, and a coupling pushes the two frequencies "
                "apart.",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _bounce(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (10.0, 20.0, 50.0, 100.0)), pick(rng, (20.0, 50.0, 100.0, 200.0))
    f = math.sqrt(4 * k * 1e3 / m) / TWO_PI
    return Question(
        f"A {sig(m, 6)} kg machine sits on four mounts of {sig(k, 6)} kN/m each, level with its center of mass and "
        "evenly spaced about it. At what frequency does it bounce?",
        f,
        f"Bounce is a pure mode here: the four mounts in parallel, 4k = {number(4 * k)} kN/m, carry m: "
        f"f = √(4k/m)/2π = {number(f)} Hz.",
        unit="Hz",
        setup=dict(mass=m, stiffness=k * 1e3, rpm=0.0, release=4),
    )


def _roll(rng: np.random.Generator) -> Question:
    m = pick(rng, (10.0, 20.0, 40.0))
    w, h = pick(rng, (0.4, 0.5, 0.6)), pick(rng, (0.3, 0.4, 0.6))
    s, k = pick(rng, (0.1, 0.12, 0.15)), pick(rng, (20.0, 50.0, 100.0))
    i_xx = m * (w * w + h * h) / 12
    f = math.sqrt(4 * k * 1e3 * s * s / i_xx) / TWO_PI
    return Question(
        f"A {sig(m, 6)} kg box, {sig(w * 1000, 6)} mm wide and {sig(h * 1000, 6)} mm tall, sits on four mounts of "
        f"{sig(k, 6)} kN/m along their axes, {sig(s * 1000, 6)} mm either side of its center and level with its center "
        "of mass. At what frequency does it roll?",
        f,
        f"Level with the center of mass, roll is pure: each mount stretches s<sub>y</sub>θ, so the roll stiffness is "
        f"4k s<sub>y</sub>² = {number(4 * k * 1e3 * s * s)} N·m/rad, against I<sub>xx</sub> = m(w² + h²)/12 = "
        f"{number(i_xx)} kg·m²: f = √(4ks<sub>y</sub>²/I<sub>xx</sub>)/2π = {number(f)} Hz.",
        unit="Hz",
        setup=dict(mass=m, width=w, height=h, track=s, stiffness=k * 1e3, rpm=0.0, release=2),
    )


def _focus(rng: np.random.Generator) -> Question:
    s, h, rho = pick(rng, (0.12, 0.15, 0.2)), pick(rng, (0.03, 0.05, 0.06)), pick(rng, (0.2, 0.25))
    beta = math.degrees(Layout(track=s, drop=h, shear_ratio=rho).focus_tilt())
    return Question(
        f"Mounts {sig(s * 1000, 6)} mm either side of a machine's middle sit {sig(h * 1000, 6)} mm below its center of "
        f"mass, their stiffness across {sig(rho, 6)} of that along their axes. How far should each lean toward the "
        "middle, in degrees, to decouple sway from roll?",
        beta,
        f"The roll plane's elastic center must rise h to the center of mass: s<sub>y</sub>(1 − ρ) sin β cos β/(sin²β + "
        f"ρ cos²β) = h, so with u = tan β, h u² − s<sub>y</sub>(1 − ρ) u + hρ = 0. Its smaller root is u = "
        f"{number(math.tan(math.radians(beta)))}: β = {number(beta)}°.",
        unit="°",
        setup=dict(track=s, drop=h, shear_ratio=rho, tilt=round(beta, 2), against=Against.TILT, tab=TAB_CENTRE),
    )


def _lowered(rng: np.random.Generator) -> Question:
    return Question(
        "A box on four upright mounts level with its center of mass has six pure modes. The mounts are moved "
        "down, below the center of mass. Which modes couple?",
        0,
        "Sway with roll and fore-and-aft with pitch: the mounts' shear now acts below the center of mass, so a "
        "sideways push also turns it, and turning it also moves the mounts sideways. Bounce and yaw stay pure.",
        choices=(
            "Sway with roll, and fore-and-aft with pitch",
            "Bounce with pitch",
            "Sway with yaw",
            "None: they stay pure",
        ),
        why=(
            "",
            "Bounce and pitch couple when the mounts sit unevenly fore and aft. Lowering them keeps them even, and "
            "the vertical forces still act through the center of mass.",
            "Sway and yaw couple when the mounts sit unevenly about the vertical through the center of mass. "
            "Lowering them puts their shear below it instead.",
            "Below the center of mass the mounts' shear turns the box: a sideways push now rolls it, and a "
            "fore-and-aft one pitches it.",
        ),
        setup=dict(drop=0.08, rpm=0.0, release=0),
        predict=True,
    )


def _offset(rng: np.random.Generator) -> Question:
    return Question(
        "A box on four level mounts has its center of mass moved forward, so the mounts no longer sit evenly "
        "about it. Which modes couple?",
        0,
        "Bounce with pitch, and sway with yaw: a vertical force through the center of mass now loads the front "
        "and rear mounts unequally and turns the box, and the same goes for a sideways one about the vertical.",
        choices=(
            "Bounce with pitch, and sway with yaw",
            "Sway with roll",
            "Fore-and-aft with pitch",
            "None: they stay pure",
        ),
        why=(
            "",
            "Sway and roll couple when the mounts sit above or below the center of mass; moving it forward keeps "
            "them level with it.",
            "Fore-and-aft and pitch couple when the mounts sit above or below the center of mass; moving it forward "
            "keeps them level with it.",
            "With the mounts uneven fore and aft, a vertical force through the center of mass loads the front and "
            "rear differently, and pitches the box.",
        ),
        setup=dict(offset=0.08, rpm=0.0, release=4, against=Against.OFFSET),
        predict=True,
    )


def _stiff_shear(rng: np.random.Generator) -> Question:
    return Question(
        "Mounts as stiff across their axes as along them sit 80 mm below a box's center of mass, so sway and roll "
        "couple. Can leaning them toward the middle decouple sway and roll?",
        0,
        "No: a mount equally stiff every way is the same spring whichever way it leans, so tilting it changes nothing "
        "and the roll plane's elastic center stays at the mounts. Focusing needs k<sub>s</sub> < k<sub>a</sub>, and "
        "the softer in shear, the higher it can lift the center: d ≤ s<sub>y</sub>(1 − ρ)/2√ρ.",
        choices=(
            "No: tilting changes nothing",
            "Yes, at about 17° as for softer mounts",
            "Yes, at 45°",
        ),
        why=(
            "",
            "That tilt lifts the elastic center only because the mounts are softer across than along; equally stiff, "
            "they push the same whichever way they lean.",
            "At any tilt a mount equally stiff every way is the same spring: its lines of action don't lean.",
        ),
        setup=dict(drop=0.08, shear_ratio=1.0, against=Against.TILT, curves=True, tab=TAB_CENTRE),
        predict=True,
    )


def _decouple_spec(rng: np.random.Generator) -> Question:
    drop = pick(rng, (0.04, 0.06, 0.08))
    start = MountsTrial("", "", drop=drop)
    beta = focus_tilt(start)

    def goal(t: MountsTrial):
        modes = layout(t).modes()
        sway = max(modes.energy[1])  # the purest sway mode's share of y
        roll = max(modes.energy[3])
        return (
            kept("Depth", t.drop * 1000, drop * 1000, "mm"),
            kept("Track", t.track * 1000, start.track * 1000, "mm"),
            kept("Shear over axial", t.shear_ratio, start.shear_ratio, ""),
            Requirement("A sway mode at least 99 % sway", f"{number(100 * sway)} %", sway >= 0.99),
            Requirement("A roll mode at least 99 % roll", f"{number(100 * roll)} %", roll >= 0.99),
        )

    return Question(
        f"These mounts sit {sig(drop * 1000, 6)} mm below the box's center of mass, so sway and roll couple. Without "
        "moving them or changing their stiffness, make a mode at least 99 % sway and another at least 99 % roll.",
        0,
        f"Lean them toward the middle until the roll plane's elastic center reaches the center of mass: "
        f"h u² − s<sub>y</sub>(1 − ρ) u + hρ = 0 with u = tan β gives β = {number(beta)}°.",
        setup=dict(drop=drop, against=Against.TILT, tab=TAB_CENTRE),
        goal=goal,
        design=dict(drop=drop, tilt=round(beta, 2), against=Against.TILT, tab=TAB_CENTRE),
    )


def _transmitted(rng: np.random.Generator) -> Question:
    fn, f, zeta = pick(rng, (8.0, 10.0, 12.0, 15.0)), pick(rng, (25.0, 40.0, 50.0)), pick(rng, (0.03, 0.05, 0.1))
    r = f / fn
    t = math.hypot(1, 2 * zeta * r) / math.hypot(1 - r * r, 2 * zeta * r)
    return Question(
        f"A machine bounces on its mounts at {sig(fn, 6)} Hz, the mounts' damping ratio ζ = {sig(zeta, 6)} in that "
        f"mode. Running at {sig(f, 6)} Hz, what fraction of its vertical out-of-balance force reaches the floor, in %?",
        100 * t,
        f"A pure mode passes on the Vibration isolation page's transmissibility, √(1 + (2ζr)²)/√((1 − r²)² + (2ζr)²), "
        f"r = f/f<sub>n</sub> = {number(r)}: {number(100 * t)} %.",
        unit="%",
    )


def _roll_axis(rng: np.random.Generator) -> Question:
    length, gamma = pick(rng, (0.7, 0.8, 1.0)), pick(rng, (10.0, 15.0, 20.0, 30.0))
    body = Body(20.0, length, 0.5, 0.6)
    i_xx, _, i_zz = body.inertia
    tra = math.degrees(math.atan(i_xx / i_zz * math.tan(math.radians(gamma))))
    return Question(
        f"An engine block (a uniform box {sig(length * 1000, 6)} mm long, 500 mm wide, 600 mm tall) has its crank "
        f"tilted {sig(gamma, 6)}° up from its length, in the length–height plane. Its firing torque is about the "
        "crank. About what axis would it turn, free: how many degrees up from its length?",
        tra,
        f"I α = T n, so α ∥ I⁻¹n: with n = (cos γ, 0, sin γ), tan γ' = (I<sub>xx</sub>/I<sub>zz</sub>) tan γ, "
        f"I<sub>xx</sub> = m(w² + h²)/12 and I<sub>zz</sub> = m(l² + w²)/12: γ' = {number(tra)}°. (The mass "
        "cancels.)",
        unit="°",
        setup=dict(excitation=Excitation.TORQUE, length=length, crank=gamma, spin_inertia=0.0, start=START_RUN),
    )


def _torque_modes(rng: np.random.Generator) -> Question:
    return Question(
        "An engine's firing torque about its crank (along x, a principal axis) acts on a block whose mounts are "
        "level with its center of mass and even about it. Which modes does it drive?",
        0,
        "The roll mode alone: the modes are pure, and only the roll mode's shape turns about x, so only its modal "
        "force φᵀQ is not zero.",
        choices=("Roll alone", "Roll and sway", "All six", "Bounce and pitch"),
        why=(
            "",
            "Roll couples with sway only when the mounts sit above or below the center of mass; these are level "
            "with it, so the modes are pure.",
            "With pure modes only the roll mode's shape turns about x, so only its modal force φᵀQ isn't zero.",
            "A torque about x turns the block about x, which is roll; the bounce and pitch shapes don't turn about x.",
        ),
        setup=dict(excitation=Excitation.TORQUE, start=START_RUN),
        predict=True,
    )


def _more_damping(rng: np.random.Generator) -> Question:
    return Question(
        "A machine runs well above its mounts' modes, at 3000 rpm. Its mounts' dampers are made three times "
        "stronger. What happens to the force reaching the floor at the running speed?",
        0,
        "It rises: a viscous damper pushes iωc, harder the faster the motion, so well above the modes it passes more "
        "on (here 23.3 N becomes 30.4 N). It does cut the resonances, passed on the way up, to a third.",
        choices=("It rises", "It falls to a third", "It hardly changes", "It falls to a ninth"),
        why=(
            "",
            "Damping cuts the force near a resonance; well above it a damper's force, iωc times the motion, is added "
            "to the spring's, so more gets through.",
            "That's rubber's hysteretic damping, the same at every frequency; a viscous damper's grows with the "
            "speed, and well above resonance it adds to the force.",
            "Well above resonance the damper's force adds to the spring's: more damping passes more on.",
        ),
        setup=dict(zeta=0.15, rpm=3000.0, ramp=8.0, start=START_RUN_UP, tab=TAB_FORCE),
        predict=True,
    )


def _isolation_spec(rng: np.random.Generator) -> Question:
    rpm = pick(rng, (1200.0, 1500.0, 1800.0))
    start = MountsTrial("", "", rpm=rpm)

    def ratio(t: MountsTrial) -> float:
        sp = spectrum(layout(t), 0.0, drive(t), np.array([t.rpm]))
        return float(sp.total[0] / sp.applied[0])

    # the stiffest mounts that pass a tenth, then 10 % softer (the box shows a tenth of a kN/m)
    k = scipy.optimize.brentq(
        lambda log_k: ratio(MountsTrial("", "", rpm=rpm, stiffness=math.exp(log_k))) - 0.1, math.log(1e3), math.log(5e4)
    )
    best = math.floor(0.9 * math.exp(k) / 100) * 100

    def goal(t: MountsTrial):
        now = ratio(t)
        return (
            kept("Speed", t.rpm, rpm, "rpm"),
            kept("Mass", t.mass, start.mass, "kg"),
            kept("Unbalance", t.unbalance * 1e3, start.unbalance * 1e3, "kg·mm"),
            kept("Depth", t.drop * 1000, start.drop * 1000, "mm"),
            kept("Damping", t.zeta, start.zeta, ""),
            Requirement(
                "At most 10 % of the unbalance's force reaching the floor", f"{number(100 * now)} %", now <= 0.1
            ),
        )

    return Question(
        f"This machine runs at {sig(rpm, 6)} rpm, and too much of its unbalance reaches the floor. Choose its mounts' "
        "stiffness so that at most 10 % does.",
        0,
        "Softer mounts lower every mode; the force through them falls as (f<sub>n</sub>/f)² above √2 f<sub>n</sub>. "
        f"About {number(best / 1000)} kN/m does it (the Floor force tab, with its theory, shows the force against the "
        "speed).",
        setup=dict(rpm=rpm, theory=True, tab=TAB_FORCE),
        goal=goal,
        design=dict(rpm=rpm, stiffness=best, theory=True, tab=TAB_FORCE),
    )


PROBLEMS = tuple(
    Problem(key, title, "mounts_page", f"See {page_link('mounts_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("bounce", "Bounce on four mounts", "modes", "Six modes, and how pure they are", _bounce),
        ("roll", "Roll on four mounts", "stiffness", "The stiffness matrix", _roll),
        ("focus", "The focal tilt", "decoupling", "Decoupling", _focus),
        ("lowered", "Predict: mounts below", "decoupling", "Decoupling", _lowered),
        ("offset", "Predict: an offset center of mass", "elastic-centre", "The elastic center", _offset),
        ("stiff-shear", "Predict: mounts stiff in shear", "decoupling", "Decoupling", _stiff_shear),
        ("decouple-spec", "Spec: decouple sway and roll", "decoupling", "Decoupling", _decouple_spec),
        ("transmitted", "Through the mounts", "floor", "What reaches the floor", _transmitted),
        ("roll-axis", "The torque roll axis", "torque-roll-axis", "The torque roll axis", _roll_axis),
        ("torque-modes", "Predict: a firing torque", "forced", "The forced response", _torque_modes),
        ("more-damping", "Predict: stronger dampers", "floor", "What reaches the floor", _more_damping),
        ("isolation-spec", "Spec: isolate the floor", "floor", "What reaches the floor", _isolation_spec),
    )
)

TIPS = {
    "mass": "<p>The box's mass. Drag the corner grip on the box to change it as it runs.</p>",
    "length": "<p>The box's size along x (fore and aft).</p>",
    "width": "<p>Its size along y (sideways).</p>",
    "height": "<p>Its size along z (up): I<sub>xx</sub> = m(w² + h²)/12, I<sub>yy</sub> = m(l² + h²)/12, "
    "I<sub>zz</sub> = m(l² + w²)/12.</p>",
    "offset": "<p>How far the center of mass sits ahead of the mounts' middle. Drag the dot (the center of mass) on "
    "the box fore and aft.</p>",
    "span": "<p>Half the mounts' spacing fore and aft, s<sub>x</sub>.</p>",
    "track": "<p>Half their spacing sideways, s<sub>y</sub>. Drag a mount's foot sideways.</p>",
    "drop": "<p>How far below the center of mass the mounts act, d (negative: above it). Drag a mount's foot up or "
    "down.</p>",
    "tilt": "<p>Each mount's axis leaning toward the middle seen from the front, β: a V (focalized) mount system. "
    "Drag the handle at a mount's top.</p>",
    "stiffness": "<p>Each mount's stiffness along its axis, k<sub>a</sub>.</p>",
    "shear": "<p>Its stiffness across its axis over along it, ρ = k<sub>s</sub>/k<sub>a</sub> (rubber mounts: about "
    "0.2–0.5).</p>",
    "zeta": "<p>The mounts' dampers, each along with its spring (C<sub>m</sub> = βK<sub>m</sub>), set so a pure bounce "
    "has this damping ratio; a mode at f has ζf/f<sub>bounce</sub>.</p>",
    "excitation": "<p>What the disc does to the box: its unbalance, a force mₑeΩ² going round its axis, or a torque "
    "about its axis twice a turn (a four-cylinder engine's firing).</p>",
    "rpm": "<p>The disc's speed Ω, which Run up climbs to. Changed while it runs, the speed goes there at once.</p>",
    "unbalance": "<p>mₑe: the unbalanced mass times its distance from the axis. Drag the disc on the box to move "
    "where it turns.</p>",
    "torque": "<p>The torque's amplitude about the disc's axis.</p>",
    "crank": "<p>The disc's axis tilted up from x, in the x–z plane. Drag the end of the disc's axis.</p>",
    "spin": "<p>The disc's moment of inertia about its axis, J<sub>p</sub>: spinning, its angular momentum J<sub>p</sub>Ω "
    "couples the box's turns across its axis (pitch and yaw, for an axis along x).</p>",
    "ramp": "<p>How long Run up takes from standstill to the speed (and Run down back).</p>",
    "run_up": "<p>Speed the disc up to the Speed box's speed at a steady rate. Press again to hold the speed.</p>",
    "run_down": "<p>Slow the disc to a stop at a steady rate. Press again to hold the speed.</p>",
    "against": "<p>What the Frequencies tab plots the modes against.</p>",
    "curves": "<p>Draw the six frequencies swept across the whole range, the rest as set.</p>",
    "theory": "<p>Draw the steady force on the floor at every speed, worked out in frequency.</p>",
}
VIEW_TIP = (
    "<p>The box on its mounts in 3D, its motion magnified to be seen (the factor is at the bottom): drag off the box "
    "to turn the view, double-click to reset it. Drag the box and let go to pluck it. Grips: the dot is the center of "
    "mass (drag it fore and aft), the ring under a mount sets the mounts' depth and track, the one at its top their "
    "tilt, the disc where it sits, the end of its axis the axis's tilt, and a corner the mass. Dotted: where the box "
    "rests; the cross, the elastic center.</p>"
)
TABLE_TIP = (
    "<p>The six modes at the disc's speed now: each one's frequency, how its kinetic energy splits among the three "
    "translations and three rotations about the center of mass (100 % in one: a pure, decoupled mode), and how "
    "hard the load drives it. Click a row to let the box go in that mode.</p>"
)
STRIP_TIP = (
    "<p>The box's motion as it runs: its three translations (above, the center of mass's) and three turns (below). "
    "A change is marked where it was made.</p>"
)
FORCES_TIP = (
    "<p>The forces on the box now, each where it acts (the box held still, its outline): the floor's push back "
    "through each mount, the load, and their sum, m times the center of mass's acceleration. Sized to the last few "
    "seconds' largest.</p>"
)
FREQUENCIES_TIP = (
    "<p>The six frequencies against the quantity picked: a point lands for each mode whenever it changes. Each is "
    "colored by the coordinate with most of the mode's energy.</p>"
)
FORCE_TIP = (
    "<p>Each turn's largest force on the floor against the speed, built as the speed runs up and down: all four "
    "mounts' (thick) and each one's; dashed, the unbalance's own force, which a bolted-down machine would pass "
    "straight on.</p>"
)
CENTRE_TIP = (
    "<p>The box seen from the front (the roll plane, above) and from the side (the pitch plane, below): the mounts, "
    "their lines of action (dotted), the center of mass (dot) and each plane's elastic center (cross).</p>"
)

NOTES_HTML = load_notes("rigid_mounts", figures=mounts_figures.FIGURES, trials=trials_html(TRIALS))
