"""The Gyroscope page's Things to try, practice problems and notes (#478 Phase 5): its trial dataclass (the page's
state: Defaults, trials and problems share it), the settings and the tabs it names, the eight trials, and the
problems, each worked from its printed numbers with core/gyroscope.py and core/sliding_top.py; `NOTES_HTML`, the
Theory, gathered without Qt.

`GyroscopePage.apply_trial` applies a trial; the page re-exports `TRIALS` and `PROBLEMS`, where the practice window
and the Theory tab look for them. `tests/numbers/test_numbers_gyroscope.py` checks the trials' numbers, `tests/test_practice.py`
the problems.
"""

from __future__ import annotations

import enum
import math
from dataclasses import dataclass

import numpy as np
import scipy.optimize

from ..core.gyroscope import RPM, Launch, Motion, Shape, Top, least_spin, steady_precession
from ..core.practice import Prediction, Problem, Question, Requirement, kept, number, pick, rounded
from ..core.sliding_top import RoundTop
from ..view_models.text import number as sig
from . import gyroscope_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TAB_PATH, TAB_PRECESSION, TAB_POTENTIAL, TAB_THEORY = range(4)
PLAYBACK = (0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
REAL_TIME = PLAYBACK.index(1.0)


# the page's tips (native/app/src/gyroscope_page.rs, native/app/src/gyroscope_drawn.rs), here for the port's page too (course/native_data.py)
TIPS = {
    "setting": "<p>The disk (or square) with its tip held in a cup (it can turn there but not slide), the same on a "
    "round tip that slides and rolls on a table, or a tippe top (a ball weighted low) on a table. Changing it lets "
    "the top go again.</p>",
    "shape": "<p>A disk, or a square plate: a quarter turn leaves the square as it was, so its moment is the same "
    "about every line across its axis, and it is a symmetric top too. Changing it lets the top go again.</p>",
    "mass": "<p>The disk's mass (the stem's left out). Changed as it runs, its angular momentum is kept: a heavier top "
    "precesses faster, right there.</p>",
    "radius": "<p>The disk's radius: I₃ = mr²/2. Changed as it runs, its angular momentum is kept.</p>",
    "side": "<p>The square's side: I₃ = ms²/6, the same as a disk of radius s/√3.</p>",
    "ball": "<p>The tippe top's ball's radius R (its stem left out).</p>",
    "height": "<p>From the tip to the disk's center, l: gravity's arm, and I₁ = m(r²/4 + l²) about the tip. Changed "
    "as it runs, its angular momentum is kept.</p>",
    "gravity": "<p>g: 9.81 m/s² on Earth; 0 for a free top. Set it to 0 as it precesses and it wobbles freely.</p>",
    "tip_radius": "<p>The round tip's radius R: its center is R up the axis from the end of the stem, and the disk's "
    "center a = l − R above that. Changing it lets the top go again.</p>",
    "friction": "<p>μ, Coulomb's friction between the tip and the table: μN against the slip (smoothed below "
    "5 mm/s). 0.01 is a polished, oiled surface; 0.3 is wood. It changes as it runs.</p>",
    "low": "<p>How far the tippe top's center of mass sits below the ball's center, −a (a &lt; 0): α = −a/R.</p>",
    "ratio": "<p>I₁/I₃ about the center of mass (I₃ = 0.4mR², a ball's). It turns over if 1 − α &lt; I₁/I₃ &lt; "
    "1 + α.</p>",
    "spin": "<p>ω₃, the spin about the axis it's let go with (ψ̇ + φ̇ cos θ). Negative spins it the other way. To "
    "change it as it runs, hold the ring on its rim.</p>",
    "tilt": "<p>The axis's angle from the vertical when it's let go, its tilt not changing then (a turning point).</p>",
    "launch": "<p>How it's let go: not precessing (φ̇ = 0), at the slow or fast steady rate (where there is one), "
    "or at the rate set below.</p>",
    "precession": "<p>φ̇, the axis's rate round the vertical when it's let go.</p>",
    "vectors": "<p>Draw L, ω and gravity's moment τ (on a table, friction F) on the top.</p>",
    "theory": "<p>Draw the steady precession rates at the tilt now against the spin, beside your points.</p>",
}
TILT_TIP = (
    "<p>The axis's tilt from the vertical as it runs, each change marked. Dashed: the turning points it has now, "
    "from its energy and its two momenta.</p>"
)
TABLE_TILT_TIP = "<p>The axis's tilt from the vertical as it runs, the last minute, each change marked.</p>"
POTENTIAL_TIP = (
    "<p>The tilt moves in U(θ) = (p<sub>φ</sub> − p<sub>ψ</sub> cos θ)²/2I₁ sin²θ + mgl cos θ with energy E′, from "
    "the momenta it has now: it nods between where U = E′ (dashed). A push or a spin moves the curve. The dot is "
    "the tilt now.</p>"
)
ENERGY_TIP = (
    "<p>E<sub>λ</sub>(θ), the least energy the top can have at each tilt with its Jellett's λ, which friction can't "
    "change (solid), and its energy against its tilt as it runs (thin), down to the dot, now. Friction takes energy "
    "out, so it sinks onto the curve, toward its lowest point.</p>"
)
PRECESSION_TIP = (
    "<p>Your points: each run let go or changed, once it has run 3 s, lands at its spin and the precession rate "
    "measured from its axis turning round (and moves as it runs on). <i>Show the theory</i> draws the two steady "
    "rates at the tilt now.</p>"
)
PATH_TIP = (
    "<p>The end of the axis, seen from above since the last change, the axis's length 1. Dotted: the turning "
    "points it has now.</p>"
)
TRACK_TIP = "<p>The tip's track on the table (mm), seen from above, since the last change.</p>"
FORCES_TIP = (
    "<p>The top cut free, seen side on in the plane of its axis: its weight mg at its center of mass and the cup's "
    "push R at its tip (on a table, the normal force N and friction F where it touches), which add up to its mass "
    "times its center's acceleration (ma, dashed). Under them, out of this plane: gravity's moment about the tip, "
    "which turns L round (the precession), each force's part across the plane, and the hand's.</p>"
)
VIEW_TIP = (
    "<p>The top on its tip, in 3D: drag off the top to turn the view, double-click to reset it. The line through "
    "the disk is its axis and the tick on the disk a mark that turns with it; the thin line is where the end of the "
    "axis has been, between the dotted circles at the turning points it has now. With <i>Vectors</i> ticked: the "
    "angular momentum L, the angular velocity ω and gravity's moment τ (on a table, friction F), each scaled to "
    "fit.</p>"
    "<p><b>Handle it as it runs:</b> drag from the end of its axis and let go to <b>push</b> it; hold the ring "
    "on its rim and drag along the rim to <b>spin it</b> up (with the spin) or down (against it).</p>"
)


class Setting(enum.Enum):
    CUP = "Its tip in a cup"
    TABLE = "On a round tip, on a table"
    TIPPE = "A tippe top, on a table"


SETTINGS = tuple(Setting)


@dataclass(frozen=True)
class GyroTrial:
    name: str
    note: str
    mass: float = 0.5
    radius: float = 0.04
    height: float = 0.03
    gravity: float = 9.81
    spin_rpm: float = 1500.0
    tilt: float = 30.0  # degrees from the vertical
    launch: Launch = Launch.REST
    precession: float = 0.0  # rad/s, with Launch.SET
    playback: int = REAL_TIME  # index into PLAYBACK
    tab: int = TAB_PATH
    setting: Setting = Setting.CUP
    tip_radius: float = 0.01  # m, on a table
    friction: float = 0.3  # μ, on a table
    low: float = 0.0045  # m, a tippe top's weight below its center
    ratio: float = 0.8  # a tippe top's I₁/I₃
    shape: Shape = Shape.DISC  # radius is a square's side, or a rectangle's w
    breadth: float = 0.04  # m, a rectangle's other side b
    predict: Prediction | None = None  # asked before it runs (Things to try)

    @property
    def top(self) -> Top:
        """The disk on its stem (a tippe top's ball: its mass and radius)."""
        return Top(self.mass, self.radius, self.height, self.gravity, self.shape, self.breadth)

    @property
    def round_top(self) -> RoundTop | None:
        """The top on a table, or None in the cup."""
        if self.setting is Setting.TABLE:
            return RoundTop.disc(self.top, self.tip_radius, self.friction)
        if self.setting is Setting.TIPPE:
            return RoundTop.tippe(self.mass, self.radius, self.low, self.ratio, self.friction, self.gravity)
        return None

    @property
    def motion(self) -> Motion:
        """Let go as set; an asymmetric top has no steady precession to start at, so it starts at rest."""
        top = self.top
        launch = self.launch if top.symmetric or self.launch is Launch.SET else Launch.REST
        return Motion.launched(top, self.spin_rpm * RPM, math.radians(self.tilt), launch, self.precession)


TRIALS = (
    GyroTrial(
        "Let go at rest",
        "A 0.5 kg disk 40 mm in radius, 30 mm up its stem, spun at 1500 rpm and let go at 30° without pushing it "
        "round. It doesn't fall: it drops only to 31.5° and comes back, nodding 14.7 times a second, while the "
        "whole top precesses round at 2.39 rad/s (a turn in 2.63 s). Each nod starts from rest, so the axis's "
        "path (the Path tab) has a cusp at the top of each.",
        predict=Prediction(
            "Let go at 30° spinning at 1500 rpm, without being pushed round. What does the tip of its axis trace?",
            ("A circle", "Cusps: it stops, dips and goes on", "Loops", "Smooth waves"),
            1,
            why=(
                'A circle is steady precession, which needs the right push round. Let go at rest, it nods, stopping at the top of each nod.',
                '',
                'Loops need the precession to turn backward at the top of each nod: let go pushed back. Let go at rest, it just stops there.',
                'Waves need it never to stop precessing: let go pushed forward. At rest, each nod starts from a standstill, a cusp.',
            ),
        ),
    ),
    GyroTrial(
        "Steady precession",
        "The same top let go already precessing at the slow steady rate, 2.39 rad/s: the root of "
        "<m>I₁</m> cos <m>θ φ̇</m>² − <m>I₃ω₃φ̇</m> + <m>mgl</m> = 0. It doesn't nod at all, and its axis traces a circle; "
        "after a few seconds its rate lands on the Precession tab. <m>mgl</m>/<m>I₃ω₃</m> = 2.34 rad/s is the fast "
        "top's estimate of it. Push its axis across (drag the end of it) and it nods.",
        launch=Launch.SLOW,
        tab=TAB_PRECESSION,
        predict=Prediction(
            "Let go already turning round at the slow steady rate. What does the tip of its axis trace?",
            ("Cusps", "Loops", "Smooth waves", "A circle"),
            3,
            why=(
                "Cusps come from starting at rest. At the steady rate it has just the push round it needs: a circle.",
                "Loops need it let go turning backward. At the steady rate it doesn't nod at all: a circle.",
                "Waves need it let go turning round slower or faster than the steady rate. At that rate it holds its tilt.",
                "",
            ),
        ),
    ),
    GyroTrial(
        "Spun slowly",
        "At 600 rpm the nods are deep, from 30° to 43.9°, and slow, 4.53 a second; the precession is 6.70 rad/s "
        "on average. The fast top's estimates (nods 2<m>I₁mgl</m> sin <m>θ</m>/(<m>I₃ω₃</m>)² = 8.7° deep, at <m>I₃ω₃</m>/2π<m>I₁</m> = 6.2 Hz) no "
        "longer hold. Spin it up by the rim as it runs and watch the nods shrink.",
        spin_rpm=600.0,
        playback=PLAYBACK.index(0.25),
        predict=Prediction(
            "The first trial's top spun at 600 rpm instead of 1500, let go at rest at 30°. How do its nods change?",
            ("Deeper and slower", "Shallower and faster", "Just the same", "It falls over"),
            0,
            why=(
                "",
                "Less spin is less angular momentum for gravity to turn: it dips further before it's turned, and nods more slowly.",
                "The nods depend on the spin: with less, gravity's moment turns it further, from 30° to 43.9°, 4.53 times a second.",
                "It still has enough spin to be turned round rather than fall: it dips to 43.9° and comes back.",
            ),
        ),
    ),
    GyroTrial(
        "Nearly upright at 400 rpm",
        "At 400 rpm, under the 467 rpm that <m>I₃ω₃</m> &gt; 2√(<m>I₁mgl</m>) asks, upright is unstable: let go at 2°, it "
        "falls to 62.2° before it comes back up, nearly a second a nod. At 1000 rpm it sleeps, nodding between 2° "
        "and 2.26°. A real top's spin dies away in the friction at its tip, and once under 467 rpm it starts to "
        "wobble.",
        spin_rpm=400.0,
        tilt=2.0,
        tab=TAB_POTENTIAL,
        predict=Prediction(
            "At 1000 rpm the top sleeps upright; it needs 467. Let go at 2° spinning at only 400 rpm, what does it do?",
            (
                "It stays near 2°, nodding a little",
                "It falls far and comes back up",
                "It stands upright",
                "It precesses at 2° without nodding",
            ),
            1,
            why=(
                "Under 467 rpm upright is unstable: a 2° lean isn't held but grows, to 62°, before it comes back.",
                '',
                'To stand upright it has to spin faster than 467 rpm; at 400 upright is unstable.',
                'Steady precession at 2° needs a fast enough spin; under 467 rpm upright is unstable, and it falls far.',
            ),
        ),
    ),
    GyroTrial(
        "No gravity: nutation is the free wobble",
        "With g = 0 and let go precessing at 5 rad/s, nothing acts on it, so <b>L</b> stays put, 28.5° from the "
        "vertical, and the axis turns round L once every 2π<m>I₁</m>/|<b>L</b>| = 65.0 ms. Seen from the vertical, its tilt "
        "nods between 27.0° and 30°: nutation is this free wobble, which gravity's precession carries round. Set g "
        "back to 9.81 as it runs and watch gravity carry it round.",
        gravity=0.0,
        launch=Launch.SET,
        precession=5.0,
        playback=PLAYBACK.index(0.05),
        tab=TAB_PATH,
    ),
    GyroTrial(
        "A square top",
        "A 0.5 kg square plate 69.28 mm on a side in place of the disk: <m>I₃</m> = <m>ms</m>²/6 = 4 kg·cm², the first trial's "
        "disk's <m>mr</m>²/2 (<m>r</m> = <m>s</m>/√3 = 40 mm), and about every line across its axis <m>ms</m>²/12, that disk's <m>mr</m>²/4. So it "
        "does just what the disk did: drops to 31.5°, nods 14.7 times a second and precesses at 2.39 rad/s. Its "
        "corners make no difference; only its moments do.",
        shape=Shape.SQUARE,
        radius=0.06928,
        predict=Prediction(
            "The first trial's disk swapped for a square plate of the same mass, 69.28 mm on a side, let go the same way. "
            "How does it move?",
            ("Just as the disk did", "It wobbles four times a turn, at its corners", "It precesses faster"),
            0,
            why=(
                "",
                "Its motion depends only on its moments of inertia, and the square's equal the disk's: no wobble from its corners.",
                "Its moments equal the disk's, so it precesses at the disk's 2.39 rad/s.",
            ),
        ),
    ),
    GyroTrial(
        "On a slippery table",
        "Out of the cup: a disk 20 mm up a stem whose tip is rounded to 10 mm, let go at 20° spinning at 1500 rpm "
        "on a table with <m>μ</m> = 0.01. Its tip slides, and friction raises it: under 10° in 12 s, 5° in 19 s. Jellett's "
        "<m>λ</m> = <m>I₃ω₃</m>(<m>a</m> + <m>R</m> cos <m>θ</m>) stays put as friction takes energy out, and the least energy <m>λ</m> allows (the Potential "
        "tab) is upright. Below 4.6° (sin <m>θ</m> = <m>μI₃</m>/<m>maR</m>) friction can make its tip roll instead, and the rise stalls "
        "there, spinning at 1457 rpm (upright, <m>λ</m> would leave 1455). On wood (<m>μ</m> = 0.3) its tip catches and rolls, "
        "and it doesn't rise.",
        setting=Setting.TABLE,
        height=0.02,
        friction=0.01,
        tilt=20.0,
        playback=PLAYBACK.index(2.0),
        tab=TAB_POTENTIAL,
        predict=Prediction(
            "Out of the cup, on a slippery table: a disk on a round tip let go at 20°, spinning fast. Its tip slides. "
            "What does friction do to its tilt?",
            ("It falls over", "It rises toward upright", "Nothing: it holds at 20°"),
            1,
            why=(
                "Friction takes energy out, and with Jellett's λ held the least energy is upright: it rises.",
                "",
                "The tip slides, and friction at it turns the top up: from 20° to under 10° in 12 s.",
            ),
        ),
    ),
    GyroTrial(
        "A tippe top spun fast",
        "A 20 g ball 15 mm in radius, weighted 4.5 mm below its center (<m>α</m> = 0.3), with <m>I₁</m>/<m>I₃</m> = 0.8, spun at "
        "1200 rpm on its bottom, 5° off upright. 1 − <m>α</m> &lt; <m>I₁</m>/<m>I₃</m> &lt; 1 + <m>α</m> and it spins faster than 468 rpm, so "
        "turned over is the least energy Jellett's <m>λ</m> allows: friction turns it over, past 90° in 1.8 s, and it ends "
        "on its top spinning at <m>λ</m>/<m>I₃</m>(<m>R</m> − <m>a</m>) = 643 rpm, the same way seen from above but the other way about its "
        "own axis. Its center of mass rises 9 mm, and half its energy goes in the friction. At 400 rpm, under 468, "
        "it stays up.",
        setting=Setting.TIPPE,
        mass=0.02,
        radius=0.015,
        spin_rpm=1200.0,
        tilt=5.0,
        playback=PLAYBACK.index(0.25),
        tab=TAB_POTENTIAL,
        predict=Prediction(
            "A ball weighted below its center, spun at 1200 rpm on its bottom, 5° off upright, on a table. What does it do?",
            (
                "It stays upright, its weight low",
                "It turns over onto its top, the weight up",
                "It rolls onto its side and spins there",
            ),
            1,
            why=(
                "Spun this fast, friction at the table turns it over: inverted is the least energy its Jellett's λ allows.",
                '',
                'It passes 90° on the way over, in 1.8 s, and goes on to its top.',
            ),
        ),
    ),
)


def _disc(rng: np.random.Generator) -> tuple[float, float, float]:
    return pick(rng, (0.2, 0.5, 1.0, 2.0)), pick(rng, (0.03, 0.04, 0.05, 0.06)), pick(rng, (0.02, 0.03, 0.04))


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _square_moments(rng: np.random.Generator) -> Question:
    m, l = pick(rng, (0.2, 0.5, 1.0, 2.0)), pick(rng, (0.02, 0.03, 0.04))
    side = pick(rng, (0.05, 0.06, 0.08, 0.1))
    top = Top(m, side, l, shape=Shape.SQUARE)
    return Question(
        f"A top is a {sig(m, 6)} kg square plate {sig(side * 1000, 6)} mm on a side on a light stem, its center {sig(l * 1000, 6)} mm "
        "above the tip. What is its moment of inertia I₁ about a line across the axis through the tip, in kg·cm²?",
        top.transverse * 1e4,
        f"About a line through its center parallel to a side a square plate has ms²/12, and a quarter turn leaves it "
        f"as it was, so it has that about every line across its axis; moved l up the axis it gains ml²: "
        f"I₁ = m(s²/12 + l²) = {sig(m, 6)} × ({number(side * side / 12)} + {number(l * l)}) m² = "
        f"{number(top.transverse * 1e4)} kg·cm². (Along the axis, I₃ = ms²/6 = {number(top.polar * 1e4)} kg·cm².)",
        unit="kg·cm²",
        setup=dict(mass=m, radius=side, height=l, shape=Shape.SQUARE),
    )


def _square_swap(rng: np.random.Generator) -> Question:
    return Question(
        "A spinning top's 40 mm disk is swapped for a square plate of the same mass, 69.3 mm on a side, at the same "
        "height, spun and let go the same way. How does its motion change?",
        0,
        "Not at all: the square's moments are ms²/6 along its axis and ms²/12 across it, about every line across it, "
        "which for s = √3 × 40 mm are the disk's mr²/2 and mr²/4. The motion depends only on the moments.",
        choices=(
            "Not at all",
            "It wobbles four times a turn, at its corners",
            "It precesses faster",
            "It nods more deeply",
        ),
        why=(
            "",
            "A top's motion depends only on its moments of inertia, and the square's, ms²/6 and ms²/12, equal the "
            "disk's: the corners don't show.",
            "The precession depends on the moments I₃ and I₁, and the square's equal the disk's.",
            "The nod depends on the moments too, and with s = √3 × 40 mm the square's are the disk's.",
        ),
        setup=dict(shape=Shape.SQUARE, radius=0.06928, tab=TAB_PATH),
        predict=True,
    )


def _moments(rng: np.random.Generator) -> Question:
    m, r, l = _disc(rng)
    top = Top(m, r, l)
    return Question(
        f"A top is a {sig(m, 6)} kg disk of radius {sig(r * 1000, 6)} mm on a light stem, its center {sig(l * 1000, 6)} mm above the "
        "tip. What is its moment of inertia I₁ about a line across the axis through the tip, in kg·cm²?",
        top.transverse * 1e4,
        f"About its own diameter a disk has mr²/4; moved l up the axis it gains ml² (parallel axes): "
        f"I₁ = m(r²/4 + l²) = {sig(m, 6)} × ({number(r * r / 4)} + {number(l * l)}) m² = {number(top.transverse)} kg·m² "
        f"= {number(top.transverse * 1e4)} kg·cm². (Along the axis, I₃ = mr²/2 = {number(top.polar * 1e4)} kg·cm².)",
        unit="kg·cm²",
        setup=dict(mass=m, radius=r, height=l),
    )


def _flat_precession(rng: np.random.Generator) -> Question:
    m, r, l = _disc(rng)
    rpm = pick(rng, (1000, 1500, 2000, 3000))
    top = Top(m, r, l)
    rate = top.weight_moment / (top.polar * rpm * RPM)
    return Question(
        f"A {sig(m, 6)} kg disk of radius {sig(r * 1000, 6)} mm spins at {sig(rpm, 6)} rpm on a light axle, its center "
        f"{sig(l * 1000, 6)} mm from the end of the axle, which rests on a pivot with the axle horizontal. How long does "
        "it take to precess once round the pivot?",
        2 * math.pi / rate,
        f"Gravity's moment mgl = {number(top.weight_moment)} N·m turns the angular momentum I₃ω₃ = "
        f"{number(top.polar)} × {number(rpm * RPM)} = {number(top.polar * rpm * RPM)} N·m·s round, at "
        f"Ω = mgl/I₃ω₃ = {number(rate)} rad/s: once in 2π/Ω = {number(2 * math.pi / rate)} s. Lying flat that is "
        "exact (the quadratic for the rate loses its I₁ cos θ term).",
        unit="s",
        setup=dict(mass=m, radius=r, height=l, spin_rpm=rpm, tilt=90.0, launch=Launch.SLOW, tab=TAB_PATH),
    )


def _steady_tilted(rng: np.random.Generator) -> Question:
    m, r, l = _disc(rng)
    tilt = pick(rng, (20, 30, 45, 60))
    top = Top(m, r, l)
    rpm = rounded(pick(rng, (1.5, 2, 3, 4)) * least_spin(top, math.radians(tilt)) / RPM, 2)
    slow, fast = steady_precession(top, rpm * RPM, math.radians(tilt))
    return Question(
        f"A top has I₁ = {number(top.transverse)} kg·m², I₃ = {number(top.polar)} kg·m² and mgl = "
        f"{number(top.weight_moment)} N·m. Spinning at {sig(rpm, 6)} rpm, at what rate can it precess slowly and steadily "
        f"at {sig(tilt, 6)}° from the vertical?",
        slow,
        f"Held at θ, the tilt's equation leaves I₁ cos θ φ̇² − I₃ω₃ φ̇ + mgl = 0, with I₃ω₃ = "
        f"{number(top.polar * rpm * RPM)} N·m·s and I₁ cos θ = {number(top.transverse * math.cos(math.radians(tilt)))}. "
        f"Its smaller root is {number(slow)} rad/s (the larger, {number(fast)} rad/s, is the fast precession); the "
        f"fast top's estimate mgl/I₃ω₃ = {number(top.weight_moment / (top.polar * rpm * RPM))} rad/s.",
        unit="rad/s",
        setup=dict(mass=m, radius=r, height=l, spin_rpm=rpm, tilt=float(tilt), launch=Launch.SLOW, tab=TAB_PRECESSION),
    )


def _sleeping(rng: np.random.Generator) -> Question:
    m, r, l = _disc(rng)
    top = Top(m, r, l)
    least = top.sleeping_spin / RPM
    return Question(
        f"A top has I₁ = {number(top.transverse)} kg·m², I₃ = {number(top.polar)} kg·m² and mgl = "
        f"{number(top.weight_moment)} N·m. How fast must it spin to sleep, upright and steady?",
        least,
        f"Upright is stable while I₃²ω₃² &gt; 4I₁mgl: ω₃ &gt; 2√(I₁mgl)/I₃ = {number(top.sleeping_spin)} rad/s = "
        f"{number(least)} rpm.",
        unit="rpm",
        setup=dict(mass=m, radius=r, height=l, spin_rpm=rounded(1.3 * least), tilt=2.0, tab=TAB_POTENTIAL),
    )


def _nutation(rng: np.random.Generator) -> Question:
    m, r, l = _disc(rng)
    rpm = pick(rng, (2000, 3000, 5000))
    top = Top(m, r, l)
    estimate = top.polar * rpm * RPM / top.transverse / (2 * math.pi)
    exact = Motion(top, rpm * RPM, math.radians(30)).nutation_hz()
    return Question(
        f"A top has I₁ = {number(top.transverse)} kg·m² and I₃ = {number(top.polar)} kg·m². Spun fast, at {sig(rpm, 6)} "
        "rpm, and let go, about how many times a second does its axis nod?",
        estimate,
        f"A fast top nods at the free top's wobble, I₃ω₃/I₁ = {number(top.polar * rpm * RPM / top.transverse)} rad/s: "
        f"{number(estimate)} Hz. (Exactly, let go at 30°, the elliptic integral gives {number(exact)} Hz.)",
        unit="Hz",
        tolerance=0.03,
        setup=dict(mass=m, radius=r, height=l, spin_rpm=rpm, tilt=30.0, playback=PLAYBACK.index(0.05)),
    )


def _faster_spin(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (2, 3, 4)))
    return Question(
        f"A fast top precesses slowly round at 30°. Spun {n} times faster and let go the same way, how does its "
        "precession change?",
        0,
        f"It precesses {n} times more slowly: the rate is about mgl/I₃ω₃. Gravity's moment is the same, and turns "
        f"an angular momentum {n} times larger.",
        choices=(f"{n} times more slowly", f"{n} times faster", "No change", f"{n * n} times more slowly"),
        why=(
            "",
            "The rate is about mgl/I₃ω₃: a larger spin is a larger angular momentum for the same moment to turn, "
            "so it's slower.",
            f"Gravity's moment is the same, but it turns an angular momentum {n} times larger: {n} times slower.",
            f"The rate goes as 1/ω₃, not 1/ω₃²: {n} times slower.",
        ),
        setup=dict(spin_rpm=1500.0 * n, tilt=30.0, launch=Launch.SLOW, tab=TAB_PRECESSION),
        predict=True,
    )


def _at_rest_path(rng: np.random.Generator) -> Question:
    return Question(
        "A fast top is let go tilted, without being pushed round. What does the tip of its axis trace?",
        0,
        "Cusps: it starts at rest, so at the top of every nod it stops (φ̇ = 0) before it falls and is turned "
        "round again.",
        choices=("Cusps", "Loops", "Smooth waves", "A circle"),
        why=(
            "",
            "Loops need the precession to run backward at a turning point, which takes a push against it; let go "
            "at rest, φ̇ only falls to 0 there.",
            "Smooth waves need it pushed round to start; let go at rest, it stops at the top of every nod: a cusp.",
            "A circle is steady precession, which needs just the right push round; let go at rest, it nods.",
        ),
        setup=dict(tilt=30.0, launch=Launch.REST, tab=TAB_PATH),
        predict=True,
    )


def _pushed_back(rng: np.random.Generator) -> Question:
    return Question(
        "A spinning top is let go tilted with a push the opposite way to its precession. What does the tip of its "
        "axis trace?",
        0,
        "Loops: the precession rate φ̇ = (a<sub>φ</sub> − a<sub>ψ</sub> cos θ)/sin²θ changes sign between the turning points, so it runs "
        "backward at one of them.",
        choices=("Loops", "Cusps", "Smooth waves", "A circle"),
        why=(
            "",
            "Cusps are a top let go at rest, φ̇ = 0 at the top of each nod. Pushed against its precession, φ̇ "
            "changes sign: loops.",
            "Pushed the opposite way, φ̇ changes sign between the turning points, so the path runs backward: loops.",
            "A circle needs the push that matches steady precession; the opposite one makes it nod and loop.",
        ),
        setup=dict(tilt=30.0, launch=Launch.SET, precession=-2.0, tab=TAB_PATH),
        predict=True,
    )


def _too_slow(rng: np.random.Generator) -> Question:
    return Question(
        "A top that sleeps at 1000 rpm (it needs 467) is let go at 2° spinning at 400 rpm instead. What does it do?",
        0,
        "It falls far: under 467 rpm upright is unstable, and it nods from 2° down to 62° and back.",
        choices=(
            "It falls far and comes back up",
            "It stays near 2°, nodding a little",
            "It stands upright",
            "It precesses at 2° without nodding",
        ),
        why=(
            "",
            "Under 467 rpm upright is unstable: a 2° lean isn't held but grows, to 62°, before it comes back.",
            "To stand upright it has to spin faster than 467 rpm; at 400 upright is unstable.",
            "Steady precession at 2° needs a fast enough spin; under 467 rpm upright is unstable, and it falls far.",
        ),
        setup=dict(spin_rpm=400.0, tilt=2.0, tab=TAB_POTENTIAL),
        predict=True,
    )


def _reverse(rng: np.random.Generator) -> Question:
    return Question(
        "A precessing top's spin is reversed and it is let go the same way. Which way does it precess?",
        0,
        "The other way: the precession turns L toward gravity's moment, and with L reversed it has to turn the "
        "other way to get there.",
        choices=("The other way", "The same way", "It doesn't precess"),
        why=(
            "",
            "Precession turns L toward gravity's moment; with L reversed, it has to turn the other way to get there.",
            "Gravity's moment is still there, and turns the reversed L: it precesses, the other way.",
        ),
        setup=dict(spin_rpm=-1500.0, tilt=30.0, launch=Launch.SLOW),
        predict=True,
    )


def _period_spec(rng: np.random.Generator) -> Question:
    m, r, l = _disc(rng)
    tilt = pick(rng, (20, 30, 45))
    top = Top(m, r, l)
    rpm = rounded(pick(rng, (2, 3, 4)) * least_spin(top, math.radians(tilt)) / RPM, 2)
    target = rounded(2 * math.pi / steady_precession(top, rpm * RPM, math.radians(tilt))[0])

    def goal(t: GyroTrial):
        now = t.motion
        rate = abs(now.mean_precession())
        return (
            kept("Mass", t.mass, m, "kg"),
            kept("Radius", t.radius * 1000, r * 1000, "mm"),
            kept("Height", t.height * 1000, l * 1000, "mm"),
            kept("Tilt", t.tilt, tilt, "°"),
            Requirement(
                f"A precession period within ±2 % of {number(target)} s",
                f"{number(2 * math.pi / rate)} s" if rate else "none",
                bool(rate) and abs(2 * math.pi / rate / target - 1) <= 0.02,
            ),
            Requirement(
                "No nodding (turning points within 0.1°)",
                f"{number(math.degrees(now.turning()[1] - now.turning()[0]), 2)}°",
                math.degrees(now.turning()[1] - now.turning()[0]) <= 0.1,
            ),
        )

    return Question(
        f"Spin this {sig(m, 6)} kg top (radius {sig(r * 1000, 6)} mm, {sig(l * 1000, 6)} mm up the stem) and let it go at {sig(tilt, 6)}° "
        f"so that it precesses steadily, once round in {number(target)} s, without nodding.",
        0,
        f"Steady at θ: I₁ cos θ φ̇² − I₃ω₃ φ̇ + mgl = 0 with φ̇ = 2π/{number(target)} s = "
        f"{number(2 * math.pi / target)} rad/s, so ω₃ = (I₁ cos θ φ̇² + mgl)/I₃φ̇: about {number(rpm)} rpm. Let "
        "it go at the slow steady rate, or it nods.",
        setup=dict(mass=m, radius=r, height=l, tilt=float(tilt), spin_rpm=rounded(rpm * 0.6), launch=Launch.REST),
        goal=goal,
        design=dict(mass=m, radius=r, height=l, tilt=float(tilt), spin_rpm=rpm, launch=Launch.SLOW),
    )


def _sleep_spec(rng: np.random.Generator) -> Question:
    m, r = pick(rng, (0.2, 0.5, 1.0)), pick(rng, (0.03, 0.04, 0.05))
    rpm = pick(rng, (600, 800, 1000))
    # the highest center that still sleeps with 20 % to spare (I₃ω₃/1.2 = 2√(I₁ mgl)), down to a tenth of a mm
    highest = scipy.optimize.brentq(lambda h: Top(m, r, h).sleeping_spin - rpm * RPM / 1.2, 1e-4, 1.0)
    best = math.floor(highest * 1e4) / 1e4

    def goal(t: GyroTrial):
        now = t.top
        return (
            kept("Mass", t.mass, m, "kg"),
            kept("Radius", t.radius * 1000, r * 1000, "mm"),
            kept("Spin", t.spin_rpm, rpm, "rpm"),
            Requirement(
                f"It sleeps with 20 % to spare (needs ≤ {number(rpm / 1.2)} rpm)",
                f"needs {number(now.sleeping_spin / RPM)} rpm",
                now.sleeping_spin / RPM <= rpm / 1.2,
            ),
            Requirement(
                f"The disk at least {number(best * 1000 * 0.9)} mm up the stem",
                f"{number(t.height * 1000)} mm",
                t.height >= 0.9 * best,
            ),
        )

    return Question(
        f"A {sig(m, 6)} kg disk of radius {sig(r * 1000, 6)} mm will spin at {sig(rpm, 6)} rpm. Set how far up its stem it sits so it "
        "sleeps with 20 % to spare in spin, as high as that allows (within 10 %).",
        0,
        f"It sleeps if I₃ω₃ &gt; 2√(I₁mgl), with I₁ = m(r²/4 + l²): raising the disk raises both I₁ and mgl, so it "
        f"needs more spin. With 20 % to spare, I₃ω₃/1.2 = 2√(I₁mgl) at about l = {number(best * 1000)} mm.",
        setup=dict(mass=m, radius=r, height=0.1, spin_rpm=rpm, tilt=2.0, tab=TAB_POTENTIAL),
        goal=goal,
        design=dict(mass=m, radius=r, height=best, spin_rpm=rpm, tilt=2.0, tab=TAB_POTENTIAL),
    )


JELLETT = "Jellett's constant: the rising top and the tippe top"


def _rising_end(rng: np.random.Generator) -> Question:
    l, R = pick(rng, (0.02, 0.025)), pick(rng, (0.01, 0.012))
    rpm, tilt = pick(rng, (1000, 1500, 2000)), pick(rng, (25, 30))
    a = l - R
    end = rpm * (a + R * math.cos(math.radians(tilt))) / (a + R)
    return Question(
        f"A disk spins at {sig(rpm, 6)} rpm on a stem whose tip is rounded to a radius of {sig(R * 1000, 6)} mm, the disk's center "
        f"{sig(l * 1000, 6)} mm above the end of the stem. Let go at {sig(tilt, 6)}° on a slippery table, it rises. If it rose "
        "all the way upright, how fast would it spin?",
        end,
        f"Friction keeps Jellett's λ = I₃ω₃(a + R cos θ), with a = l − R = {number(a * 1000)} mm the disk's center "
        f"above the tip's. Upright cos θ = 1: ω₃ = {sig(rpm, 6)} × ({number(a * 1000)} + {sig(R * 1000, 6)} cos {sig(tilt, 6)}°)/"
        f"({number(a * 1000)} + {sig(R * 1000, 6)}) = {number(end)} rpm, a little slower.",
        unit="rpm",
        setup=dict(
            setting=Setting.TABLE,
            radius=0.03,
            height=l,
            tip_radius=R,
            friction=0.01,
            spin_rpm=rpm,
            tilt=tilt,
            playback=PLAYBACK.index(2.0),
            tab=TAB_POTENTIAL,
        ),
    )


def _tippe_end(rng: np.random.Generator) -> Question:
    R, low = pick(rng, (0.012, 0.015, 0.018)), pick(rng, (0.003, 0.004, 0.005))
    rpm, tilt = pick(rng, (800, 1000, 1200, 1500)), pick(rng, (5, 10))
    end = rpm * (R * math.cos(math.radians(tilt)) - low) / (R + low)
    return Question(
        f"A tippe top is a ball {sig(R * 1000, 6)} mm in radius, its center of mass {sig(low * 1000, 6)} mm below the ball's "
        f"center. Spun at {sig(rpm, 6)} rpm on its bottom, {sig(tilt, 6)}° off upright, it turns over. How fast does it spin on "
        "its top, seen from above?",
        end,
        f"Friction keeps Jellett's λ = I₃ω₃(a + R cos θ), with a = −{sig(low * 1000, 6)} mm (the weight below the center). "
        f"Turned over λ = I₃Ω(R − a), so Ω = {sig(rpm, 6)} × ({sig(R * 1000, 6)} cos {sig(tilt, 6)}° − {sig(low * 1000, 6)})/"
        f"({sig(R * 1000, 6)} + {sig(low * 1000, 6)}) = {number(end)} rpm. About its own axis it now spins the other way.",
        unit="rpm",
        setup=dict(
            setting=Setting.TIPPE,
            mass=0.02,
            radius=R,
            low=low,
            ratio=0.9,
            spin_rpm=rpm,
            tilt=tilt,
            playback=PLAYBACK.index(0.25),
            tab=TAB_POTENTIAL,
        ),
    )


def _tippe_turns(rng: np.random.Generator) -> Question:
    ratio = pick(rng, (0.6, 0.8, 1.0, 1.4))
    over, up, side = (
        "It turns over onto its top",
        "It stays upright",
        "It rolls onto its side and spins there",
    )
    if ratio < 0.7:
        choices, why = (up, over, side), "under 1 − α, so upright stays E<sub>λ</sub>'s least: it stays up."
    elif ratio < 1.3:
        choices, why = (over, up, side), "between them, so turned over is E<sub>λ</sub>'s least: it turns over."
    else:
        choices, why = (
            (side, over, up),
            "over 1 + α, so turned over is no minimum either: E<sub>λ</sub> is least past its side, and it ends there.",
        )
    reasons = {
        up: ""
        if ratio < 0.7
        else f"Upright stays E<sub>λ</sub>'s least only for I₁/I₃ under 1 − α = 0.7; here it's {sig(ratio, 6)}.",
        over: ""
        if 0.7 <= ratio < 1.3
        else f"Turned over is E<sub>λ</sub>'s least only for I₁/I₃ between 0.7 and 1.3; here it's {sig(ratio, 6)}.",
        side: ""
        if ratio >= 1.3
        else f"It ends on its side only for I₁/I₃ over 1 + α = 1.3; here it's {sig(ratio, 6)}.",
    }
    return Question(
        f"A tippe top's weight sits 0.3 of its radius below the ball's center (α = 0.3), and I₁/I₃ = {sig(ratio, 6)} about "
        "its center of mass. Spun fast (1200 rpm) on its bottom on a table, what does it do?",
        0,
        f"1 − α = 0.7 and 1 + α = 1.3; I₁/I₃ = {sig(ratio, 6)} is {why}",
        choices=choices,
        why=tuple(reasons[c] for c in choices),
        setup=dict(
            setting=Setting.TIPPE,
            mass=0.02,
            radius=0.015,
            low=0.0045,
            ratio=ratio,
            spin_rpm=1200.0,
            tilt=5.0,
            playback=PLAYBACK.index(0.25),
            tab=TAB_POTENTIAL,
        ),
        predict=True,
    )


PROBLEMS = tuple(
    Problem(key, title, "gyroscope_page", f"See {page_link('gyroscope_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("moments", "A disk on a stem", "rigid-body", "A rigid body turning", _moments),
        ("square-moments", "A square on a stem", "square", "A rigid body turning", _square_moments),
        ("square-swap", "Predict: a square for the disk", "square", "A rigid body turning", _square_swap),
        ("flat-precession", "A wheel on a pivot", "precession", "Steady precession", _flat_precession),
        ("steady-tilted", "Steady precession", "precession", "Steady precession", _steady_tilted),
        ("sleeping", "A sleeping top", "sleeping", "The sleeping top", _sleeping),
        ("nutation", "Nutation", "nutation", "Nutation", _nutation),
        ("faster-spin", "Predict: spin it faster", "precession", "Steady precession", _faster_spin),
        ("at-rest-path", "Predict: let go at rest", "nutation", "Nutation", _at_rest_path),
        ("pushed-back", "Predict: pushed back", "nutation", "Nutation", _pushed_back),
        ("too-slow", "Predict: too slow to sleep", "sleeping", "The sleeping top", _too_slow),
        ("reverse", "Predict: the other way", "precession", "Steady precession", _reverse),
        ("period-spec", "Spec: a steady precession", "precession", "Steady precession", _period_spec),
        ("sleep-spec", "Spec: a top that sleeps", "sleeping", "The sleeping top", _sleep_spec),
        ("rising-end", "Rising to sleep", "jellett", JELLETT, _rising_end),
        ("tippe-end", "A tippe top's spin", "jellett", JELLETT, _tippe_end),
        ("tippe-turns", "Predict: will it turn over?", "jellett", JELLETT, _tippe_turns),
    )
)

NOTES_HTML = load_notes("gyroscope", figures=gyroscope_figures.FIGURES, trials=trials_html(TRIALS))
