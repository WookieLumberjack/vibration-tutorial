"""Self-excited vibration's Things to try, practice problems, tips and notes (#478, page standard item 7).

Its state is `view_models/self_excited.py`'s `SelfTrial`; the app's page (`native/app/src/self_page.rs`) binds its
controls to the Rust mirror of it and runs it live (`view_models/live_self.py`). A trial is a setup to go back to: it
sets the body, lets it go from a little off rest (a tap) and runs, and says what to look for. Its prediction is asked
only once the reader has handled the page (the app's `TrialBox`, `native/app/src/trials.rs`), about a case they haven't
tried.

Working on it: `tests/test_self_view.py` checks the trials' numbers against runs, `tests/test_practice.py` the
problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.practice import Prediction, Problem, Question, at_least, at_most, kept, number, pick, rounded
from ..core.self_excited import PARKINSON, TWO_PI, Belt, Flutter, Galloping, VanDerPol, Viv
from ..view_models.live_self import BELT, GALLOP, VIV, WING
from ..view_models.self_excited import TAB_AMPLITUDE, TAB_ONSET, TAB_PHASE, SelfTrial
from ..view_models.text import number as sig
from . import self_excited_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TIPS = {
    "body": "<p>What runs, each fed by a steady source. <b>A block on a moving belt:</b> on a spring and a damper "
    "from the wall, dragged by the belt's friction. <b>A square section in wind</b>, on a spring across it (a meter "
    "of it). <b>A cylinder in a current</b>, on a spring across it in water, shedding vortices. <b>A wing section</b>"
    " on a plunge spring and a pitch spring, in an airflow. Switched, it starts again at rest.</p>",
    "speed": "<p>What feeds it: the belt's speed, the wind's, the current's or the airspeed. Change it as it runs, "
    "or drag the handle on the belt's or the flow's arrow: nothing jumps, the source changes.</p>",
    "mass": "<p>The body's mass (a section's a meter of its length). Change it as it runs, or drag the handle on "
    "the body: a heavier one catches its extra at rest, keeping the momentum.</p>",
    "stiffness": "<p>The spring's stiffness (the wing's plunge spring), or drag the handle on it: up, stiffer.</p>",
    "damping": "<p>The damper's, or drag the handle on it: up, more.</p>",
    "static": "<p>The belt's friction coefficient where the block doesn't slip on it: what holds a stuck block.</p>",
    "kinetic": "<p>The friction coefficient the slip's friction falls toward as it grows (it falls by half within "
    "35 mm/s).</p>",
    "side": "<p>The square section's side D.</p>",
    "diameter": "<p>The cylinder's diameter D (the water it carries is ρπD²/4 a meter).</p>",
    "x_cg": "<p>The wing's center of mass behind its elastic axis, in semichords (negative: ahead of it).</p>",
    "theory": "<p>Draw the theory under the points: the linearized ζ and frequencies against the speed, the onset, "
    "galloping's averaged steady swings, the wake's own frequency.</p>",
}
# The page's plots' tips (`native/app/src/self_page.rs`'s, here so the port's export carries them).
STRIP_TIP = (
    "<p>The body's displacement, the last 20 s (the block's from the wall's spring at rest, a section's up, the "
    "wing's plunge down). A dashed line marks a change: the motion carries on through it. Paused, drag the line at "
    "the end back to see it then.</p>"
)
FORCES_TIP = (
    "<p>The forces on the body now: its spring's, its damper's and its source's (the belt's friction, the wind's, "
    "the wake's lift, the wing's lift; for the cylinder, the water's damping and the reaction of the water it "
    "carries too), and a hand's while it's held. Dashed, their sum. Watch the source's turn with the motion: "
    "pushing along it, it feeds the swing.</p>"
)
ZETA_TIP = (
    "<p>Each tap lands its damping ratio ζ (negative: growing) once it has rung four times, or grown twenty-fold, "
    "against the speed that feeds it (filled; hollow, from before a change). The wing's two modes land both. "
    "<i>Show the theory</i> draws the linearized ζ.</p>"
)
FREQ_TIP = "<p>The tap's frequency (each mode's), and the theory's.</p>"
AMPLITUDE_TIP = (
    "<p>Each steady swing (half its peak to peak) lands once it holds, or 0 once it rests, against the speed (the "
    "cylinder's as a reduced velocity U/f<sub>n</sub>D). The vertical line is the speed now; <i>Show the theory</i> "
    "draws the onset and, for galloping, the averaged steady swings (solid: they last).</p>"
)
RATIO_TIP = (
    "<p>The steady swing's frequency over the body's own. For the cylinder, the lock-in plot: near 1 over a band of "
    "speeds; the theory's dotted line is the wake's own, St U/D.</p>"
)
PHASE_TIP = (
    "<p>The phase plane: the velocity against the displacement from rest since the last change, the last few "
    "cycles; the dot is now. A growing swing spirals out, a dying one in; a limit cycle is a closed loop. For the "
    "belt, the dashed line is its speed: a stuck block rides along it.</p>"
)

# The light cylinder's spring and damper: f_n = 1 Hz and ζ = 0.5 % with its 1.96 kg of water, as the boxes print them.
LIGHT_MASS, LIGHT_STIFFNESS, LIGHT_DAMPING = 4.0, 235.42, 0.3747

TRIALS = (
    SelfTrial(
        "Negative damping on a belt",
        "A 1 kg block on a 400 N/m spring and a 0.5 N·s/m damper (<m>ζ</m> = 1.25 %) rides a belt at 0.1 m/s. "
        "Its friction falls as the slip grows: moving with the belt it slips less and is pushed harder, moving "
        "back it slips more and is pushed less. That fall is a negative damping, 3.98 N·s/m here against the "
        "damper's 0.5: <then>tapped, the swing grows (<m>ζ</m> = −0.087 lands on the Onset tab), until the block sticks "
        "to the belt and slips back: stick-slip, 7.47 mm at 2.92 Hz.",
        start_mm=0.02,
        tab=TAB_ONSET,
    ),
    SelfTrial(
        "Stick-slip",
        "At 0.02 m/s the block rides the belt, stuck, until the spring's pull beats the static friction, "
        "<m>Nμ<sub>s</sub></m> = 3.92 N, then slips back and sticks again: <then>3.49 mm at 1.88 Hz, well below its own "
        "3.18 Hz, as it spends part of each cycle stuck. In the phase plane the stuck part is flat, at the belt's "
        "speed. Speed the belt up as it runs and the swing grows, until, past about 0.2 m/s, it dies away and the "
        "block slides steadily.",
        speed=0.02,
        start_mm=0.02,
        tab=TAB_PHASE,
    ),
    SelfTrial(
        "Galloping's onset",
        "A 100 mm square section, 5 kg a meter on a spring at 2 Hz with <m>ζ</m> = 0.5 %, in a 4.5 m/s wind. "
        "Moving up, it sees the wind come from a little above, and a square's force at that angle pushes it "
        "further up (Den Hartog's d<m>C<sub>L</sub></m>/d<m>α</m> + <m>C<sub>D</sub></m> &lt; 0): a negative "
        "damping, ½<m>ρUDA<sub>1</sub></m>, that beats the structure's 2<m>mζω<sub>n</sub></m> above "
        "<m>U<sub>g</sub></m> = 3.81 m/s. <then>At 4.5 m/s, <m>ζ</m> = −0.0009, and the swing grows slowly (speed the "
        "run up), to 0.20 <m>D</m>. Tap it at other speeds to build the Onset plot.",
        body=GALLOP,
        speed=4.5,
        start_mm=4.0,
        tab=TAB_ONSET,
    ),
    SelfTrial(
        "Galloping: the wind up to 7.5 m/s and back",
        "At 6 m/s the swing settles at 0.50 <m>D</m>. Raise the wind to 7.5 m/s and it grows to 1.64 <m>D</m>; "
        "bring it back to 6 m/s and it stays large, 1.28 <m>D</m>. Between 4.7 and 7.0 m/s a square section has "
        "two steady swings that last, with one between that doesn't, and which it takes depends on where it came "
        "from. Show the theory to see the averaged swings.",
        body=GALLOP,
        start_mm=4.0,
        tab=TAB_AMPLITUDE,
        predict=Prediction(
            "The section has settled on its swing at 6 m/s. The wind is raised to 7.5 m/s for a while, then "
            "brought back to 6 m/s. Where does it settle?",
            ("On the same swing as before", "On a larger swing", "At rest"),
            1,
            why=(
                "At 7.5 m/s the smaller swing is gone and it grows to 1.64 D; back at 6 m/s the larger one, "
                "1.28 D, lasts too, and it stays there.",
                "",
                "At 6 m/s rest is unstable (past the 3.81 m/s onset): it can't come to rest.",
            ),
        ),
    ),
    SelfTrial(
        "Lock-in",
        "A 50 mm cylinder, 20 kg a meter (mass ratio 10.2), on a spring at 1 Hz in water, in a 0.275 m/s current: "
        "a reduced velocity <m>U</m>/<m>f<sub>n</sub>D</m> of 5.5. Its wake would shed at St <m>U</m>/<m>D</m> = "
        "1.1 Hz, <then>but the cylinder's motion pulls the wake to its own frequency: it swings 0.21 <m>D</m> at 1.01 "
        "<m>f<sub>n</sub></m>. Step the current up and down: over a band of speeds the frequency stays near "
        "<m>f<sub>n</sub></m>: lock-in.",
        body=VIV,
        speed=0.275,
        tab=TAB_AMPLITUDE,
    ),
    SelfTrial(
        "A light cylinder",
        "Five times lighter, 4 kg a meter (mass ratio 2.04), on a spring that keeps it at 1 Hz with 0.5 % damping, "
        "in a current at <m>U</m>/<m>f<sub>n</sub>D</m> = 7, where the 20 kg cylinder swings only 0.035 <m>D</m>: "
        "it swings 0.20 <m>D</m>, still locked in, at 1.15 <m>f<sub>n</sub></m>. A light body carries its wake "
        "farther: its lock-in band is wider.",
        body=VIV,
        speed=0.35,
        mass=LIGHT_MASS,
        stiffness=LIGHT_STIFFNESS,
        damping=LIGHT_DAMPING,
        tab=TAB_AMPLITUDE,
        predict=Prediction(
            "A cylinder five times lighter, on a spring that keeps it at 1 Hz with the same damping, in the current "
            "at U/f<sub>n</sub>D = 7, where the 20 kg one swings only 0.035 D. It swings…",
            ("less", "about as little", "much more: still locked in"),
            2,
            ordered=True,
            why=(
                "Lighter, the wake's force moves it more, not less, and it holds the wake to it over a wider band "
                "of speeds: 0.20 D.",
                "Its lock-in band is wider: at U/f<sub>n</sub>D = 7 it is still locked in, swinging 0.20 D.",
                "",
            ),
        ),
    ),
    SelfTrial(
        "A wing speeding up",
        "A wing section, plunge at 3 Hz and pitch at 6 Hz in still air, its center of mass 0.2 semichords behind "
        "its elastic axis. Its steady lift is a stiffness growing as <m>U</m>²: tapped at 18 m/s, <then>its two modes "
        "ring at 3.33 and 5.25 Hz (2.93 and 6.71 Hz at rest), closing in, the plunge-like one's damping falling "
        "(<m>ζ</m> = 0.0086). Speed it up and tap again: at 20.7 m/s, nearly met, its damping crosses zero, "
        "flutter, well below the 39.2 m/s at which the pitch spring alone would give out. Past it the swing grows "
        "until the pitch spring stiffens: 0.21 rad of pitch at 25 m/s.",
        body=WING,
        speed=18.0,
        start_mm=3.0,
        tab=TAB_ONSET,
    ),
    SelfTrial(
        "Mass balance",
        "The center of mass moved onto the elastic axis, <m>x<sub>cg</sub></m> = 0: the inertia no longer couples "
        "plunge and pitch, and at 25 m/s, where the section fluttered, a tap dies away at the plunge's own "
        "<m>ζ</m> = 0.01. The steady lift can't feed it; it only diverges, at 39.2 m/s. Lead in a control "
        "surface's leading edge does this. Halfway, <m>x<sub>cg</sub></m> = 0.1, flutter waits until 22.8 m/s.",
        body=WING,
        speed=25.0,
        x_cg=0.0,
        start_mm=3.0,
        tab=TAB_ONSET,
        predict=Prediction(
            "The section fluttered at 25 m/s. Its center of mass is moved forward onto its elastic axis (x<sub>cg"
            "</sub> = 0), and it's tapped at 25 m/s again. It…",
            ("flutters harder", "flutters as before", "dies away: no flutter"),
            2,
            ordered=True,
            why=(
                "The center of mass behind the axis is what lets the plunge and the pitch feed each other; on the "
                "axis they can't, and the tap dies away.",
                "With the center of mass on the axis the inertia no longer couples plunge and pitch: the tap dies "
                "away at the plunge's own ζ = 0.01.",
                "",
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
A1 = PARKINSON[0]
G = 9.81


def _belt_onset(rng: np.random.Generator) -> Question:
    m = pick(rng, (0.5, 1, 2))
    c = pick(rng, (0.2, 0.5, 1.0))
    ms, mk = pick(rng, (0.4, 0.5, 0.6)), pick(rng, (0.2, 0.25, 0.3))
    belt = Belt(m, 400.0, c, 0.1, ms, mk, 0.05)
    N = m * G
    return Question(
        f"A {sig(m, 6)} kg block on a spring and a {sig(c, 6)} N·s/m damper rides a belt. Its friction coefficient "
        f"falls with the slip s as μ = {sig(mk, 6)} + {sig(ms - mk, 6)} e<sup>−s/0.05 m/s</sup>. Below what belt speed "
        "is steady sliding unstable (g = 9.81 m/s²)?",
        belt.onset,
        f"The friction's slope against the block's speed is N(μ<sub>s</sub> − μ<sub>k</sub>)/v<sub>s</sub> "
        f"e<sup>−V/v<sub>s</sub></sup> with N = mg = {number(N)} N: a negative damping. It beats c while "
        f"V < v<sub>s</sub> ln(NΔμ/(v<sub>s</sub>c)) = 0.05 ln({number(N * (ms - mk) / (0.05 * c))}) = "
        f"{number(belt.onset)} m/s.",
        unit="m/s",
        setup=dict(body=BELT, mass=float(m), damping=float(c), static=float(ms), kinetic=float(mk), tab=TAB_ONSET),
    )


def _belt_zeta(rng: np.random.Generator) -> Question:
    V = pick(rng, (0.05, 0.075, 0.1))  # below the onset at every k: sliding is unstable
    k = pick(rng, (100, 400, 900))
    belt = Belt(1.0, float(k), 0.5, V, 0.4, 0.25, 0.05)
    slope = -belt.normal * 0.15 / 0.05 * math.exp(-V / 0.05)
    return Question(
        f"A 1 kg block on a {sig(k, 6)} N/m spring and a 0.5 N·s/m damper rides a belt at {sig(V, 6)} m/s. Its "
        "friction is N(0.25 + 0.15 e<sup>−s/0.05 m/s</sup>) at a slip s, with N = 9.81 N. What is its damping "
        "ratio about steady sliding? It is negative, the swing growing: give −ζ.",
        -belt.zeta,
        f"The friction's slope against the block's speed is −N × 0.15/0.05 × e<sup>−{sig(V, 6)}/0.05</sup> = "
        f"{number(slope)} N·s/m, so ζ = (c + slope)/(2√(km)) = ({number(0.5 + slope)})/(2√{sig(k, 6)}) = "
        f"{number(belt.zeta)}: −ζ = {number(-belt.zeta)}.",
        setup=dict(body=BELT, speed=float(V), stiffness=float(k), tab=TAB_ONSET),
    )


def _vdp_amplitude(rng: np.random.Generator) -> Question:
    eps, xr = pick(rng, (0.05, 0.1, 0.2, 0.3, 0.5)), pick(rng, (0.002, 0.005, 0.01, 0.02))
    a = float(VanDerPol(1.0, eps, xr).theory_amplitude(eps))
    return Question(
        f"A van der Pol oscillator, ẍ + ω<sub>n</sub>²x = ω<sub>n</sub>(ε − x²/x<sub>r</sub>²)ẋ, with ε = "
        f"{sig(eps, 6)} and x<sub>r</sub> = {sig(1000 * xr, 6)} mm. How large is its limit cycle's amplitude?",
        1000 * a,
        f"Averaging: over a cycle of x = a cos ωt the energy in, ε⟨ẋ²⟩, balances the energy out, "
        f"⟨x²ẋ²⟩/x<sub>r</sub>², at a²/4 = εx<sub>r</sub>²: a = 2x<sub>r</sub>√ε = 2 × {sig(1000 * xr, 6)} × "
        f"√{sig(eps, 6)} = {number(1000 * a)} mm.",
        unit="mm",
        setup=dict(),  # the page has no van der Pol oscillator: as it is
    )


def _vdp_growth(rng: np.random.Generator) -> Question:
    eps, f = pick(rng, (0.05, 0.1, 0.2)), pick(rng, (0.5, 1, 2, 5))
    w = TWO_PI * f
    t = 2 * math.log(10) / (eps * w)
    return Question(
        f"A van der Pol oscillator at {sig(f, 6)} Hz with ε = {sig(eps, 6)} starts from a tiny displacement. How "
        "long does its amplitude take to grow ten times, while it's still small?",
        t,
        f"Near rest it is ẍ − εω<sub>n</sub>ẋ + ω<sub>n</sub>²x = 0: poles σ ± iω<sub>d</sub> with σ = "
        f"εω<sub>n</sub>/2 = {number(eps * w / 2)} /s. The envelope grows as e<sup>σt</sup>, so ten times takes "
        f"ln 10/σ = {number(t)} s.",
        unit="s",
        setup=dict(),
    )


def _galloping(rng: np.random.Generator) -> tuple[float, float, float, float]:
    return (
        pick(rng, (0.05, 0.1, 0.2, 0.3)),
        pick(rng, (2, 5, 10, 20)),
        pick(rng, (1, 2, 3, 5)),
        pick(rng, (0.002, 0.005, 0.01)),
    )


def _section(side: float, mass: float, fn: float, zeta: float, **more) -> dict:
    """A square section's setup: its mass, spring and damper from f_n and ζ."""
    w = TWO_PI * fn
    return dict(
        body=GALLOP,
        side=float(side),
        mass=float(mass),
        stiffness=float(mass * w * w),
        damping=float(2 * zeta * mass * w),
        **more,
    )


def _galloping_onset(rng: np.random.Generator) -> Question:
    side, mass, fn, zeta = _galloping(rng)
    m = Galloping(side, mass, fn, zeta)
    return Question(
        f"A square section {sig(1000 * side, 6)} mm across, {sig(mass, 6)} kg/m, on a spring at {sig(fn, 6)} Hz with "
        f"ζ = {sig(zeta, 6)}, in air (ρ = 1.225 kg/m³). Taking Parkinson's A<sub>1</sub> = {sig(A1, 6)}, at what wind "
        "speed does it start to gallop?",
        m.onset,
        f"The wind's damping, −½ρUDA<sub>1</sub>, beats the structure's 2mζω<sub>n</sub> where U<sub>g</sub> = "
        f"4mζω<sub>n</sub>/(ρDA<sub>1</sub>) = 4 × {sig(mass, 6)} × {sig(zeta, 6)} × {number(m.omega)}/(1.225 × "
        f"{sig(side, 6)} × {sig(A1, 6)}) = {number(m.onset)} m/s.",
        unit="m/s",
        setup=_section(side, mass, fn, zeta, tab=TAB_ONSET),
    )


def _galloping_damping(rng: np.random.Generator) -> Question:
    side, mass, fn, _ = _galloping(rng)
    w = TWO_PI * fn
    U = pick(rng, (10, 15, 20, 30))
    zeta = U * 1.225 * side * A1 / (4 * mass * w)
    return Question(
        f"A square section {sig(1000 * side, 6)} mm across, {sig(mass, 6)} kg/m, on a spring at {sig(fn, 6)} Hz, "
        f"must not gallop below {sig(U, 6)} m/s (ρ = 1.225 kg/m³, A<sub>1</sub> = {sig(A1, 6)}). What damping "
        "ratio does it need at least?",
        100 * zeta,
        f"U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) ≥ {sig(U, 6)} m/s, so ζ ≥ ρDA<sub>1</sub>U/"
        f"(4mω<sub>n</sub>) = 1.225 × {sig(side, 6)} × {sig(A1, 6)} × {sig(U, 6)}/(4 × {sig(mass, 6)} × "
        f"{number(w)}) = {number(100 * zeta)} %.",
        unit="%",
        setup=_section(side, mass, fn, 0.005, speed=float(U), tab=TAB_ONSET),
    )


def _lock_in(rng: np.random.Generator) -> Question:
    d, fn = pick(rng, (0.02, 0.05, 0.1, 0.3)), pick(rng, (0.5, 1, 2, 5))
    m = Viv(d, freq_hz=fn)
    U = m.lock_in_at * fn * d
    moving = 20.0 + m.added_mass
    return Question(
        f"A cylinder {sig(1000 * d, 6)} mm in diameter on a spring at {sig(fn, 6)} Hz (in water) stands in a "
        "current. Taking a Strouhal number of 0.2, at what current speed does the shedding frequency meet its "
        "natural frequency?",
        U,
        f"Vortices shed at St U/D; that is f<sub>n</sub> at U = f<sub>n</sub>D/St = {sig(fn, 6)} × {sig(d, 6)}/0.2 "
        f"= {number(U)} m/s, a reduced velocity U/f<sub>n</sub>D of 5. Lock-in spreads over a band of speeds round "
        "it.",
        unit="m/s",
        setup=dict(
            body=VIV,
            diameter=float(d),
            stiffness=float(moving * (TWO_PI * fn) ** 2),
            damping=float(2 * 0.005 * moving * TWO_PI * fn),
            tab=TAB_AMPLITUDE,
        ),
    )


def _divergence(rng: np.random.Generator) -> Question:
    pitch, e = pick(rng, (4, 6, 8, 10)), pick(rng, (0.1, 0.2, 0.3, 0.4))
    m = Flutter(e=e, pitch_hz=pitch)
    b = m.semichord
    inertia = m.mass * (m.radius * b) ** 2
    kt = inertia * (TWO_PI * pitch) ** 2
    U = m.divergence_speed()
    return Question(
        f"A wing section of semichord b = {sig(b, 6)} m, {sig(m.mass, 6)} kg per meter of span, radius of gyration "
        f"{sig(m.radius, 6)} b, pitches at {sig(pitch, 6)} Hz. Its lift, ½ρU² × 2b × 2π per radian (ρ = 1.225), "
        f"acts {sig(e, 6)} b ahead of the elastic axis. At what speed does it diverge?",
        U,
        f"I = m(rb)² = {number(inertia)} kg·m, so k<sub>θ</sub> = I(2πf)² = {number(kt)} N·m/rad. The lift's "
        f"moment about the axis, ½ρU² × 2b × 2π × {sig(e, 6)}b per radian, uses it up at U = √(k<sub>θ</sub>/"
        f"(2πρb × {sig(e, 6)}b)) = {number(U)} m/s.",
        unit="m/s",
        setup=dict(body=WING, tab=TAB_ONSET),
    )


def _double_eps(rng: np.random.Generator) -> Question:
    return Question(
        "A van der Pol oscillator at ε = 0.2 settles on a limit cycle. ε is doubled. What happens to the cycle's "
        "amplitude?",
        0,
        "It grows √2 times, 8.9 mm to 12.6 mm: the amplitude is 2x<sub>r</sub>√ε.",
        choices=("It grows √2 times", "It doubles", "It stays the same", "It grows four times"),
        why=(
            "",
            "The amplitude is 2x<sub>r</sub>√ε: twice the ε is √2 times the swing.",
            "ε sets the cycle's size: 2x<sub>r</sub>√ε grows with it.",
            "The amplitude goes as √ε, not as ε²: √2 times.",
        ),
        setup=dict(),
        predict=True,
    )


def _faster_belt(rng: np.random.Generator) -> Question:
    return Question(
        "A block sticks and slips on a slow belt. The belt is sped up, well past where its friction stops falling "
        "steeply with the slip. What does the block do?",
        0,
        "It slides steadily: the friction's fall, a negative damping, flattens out at large slip, and once it's "
        "weaker than the damper, rest (steady sliding) is stable again.",
        choices=("It slides steadily", "It sticks and slips harder", "It sticks for good"),
        why=(
            "",
            "The swing grows with the belt's speed only while the friction still falls steeply; past the onset "
            "the damper wins and steady sliding is stable.",
            "A faster belt carries a stuck block farther before the spring breaks it free, and past the onset it "
            "never sticks: it slides steadily.",
        ),
        setup=dict(body=BELT, speed=0.02, tab=TAB_AMPLITUDE),
        predict=True,
    )


def _heavier(rng: np.random.Generator) -> Question:
    return Question(
        "A square section starts to gallop at 3.8 m/s. Its mass per meter is doubled, the frequency and damping "
        "ratio kept. Where does it start to gallop now?",
        0,
        "At twice the speed, 7.6 m/s: U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) is proportional to the "
        "mass–damping (Scruton) number mζ.",
        choices=("At twice the speed", "At √2 times the speed", "At the same speed", "At half the speed"),
        why=(
            "",
            "U<sub>g</sub> is in proportion to the mass–damping number mζ itself, not its root: twice.",
            "A heavier section takes more of the wind's energy to move: U<sub>g</sub> grows with mζ.",
            "More mass resists galloping: U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) grows with it.",
        ),
        setup=_section(0.1, 10.0, 2.0, 0.005, tab=TAB_ONSET),
        predict=True,
    )


def _past_lock_in(rng: np.random.Generator) -> Question:
    return Question(
        "A cylinder in a current swings 0.21 D at a reduced velocity of 5.5, locked in. The current rises to a "
        "reduced velocity of 9. What does the motion do?",
        0,
        "It falls to a small forced motion: the wake sheds near its own Strouhal frequency, 1.8 f<sub>n</sub>, and "
        "no longer follows the structure. Vortex-induced vibration lives in a band of speeds.",
        choices=(
            "It falls to a small forced motion",
            "It keeps growing with the current",
            "It stays about the same",
        ),
        why=(
            "",
            "Vortex-induced vibration lives in a band of speeds: past lock-in the wake sheds at its own Strouhal "
            "frequency, 1.8 f<sub>n</sub>, and no longer drives the structure at resonance.",
            "Past the lock-in band the wake stops following the structure, so the large swing goes.",
        ),
        setup=dict(body=VIV, speed=0.275, tab=TAB_AMPLITUDE),
        predict=True,
    )


def _coalescence(rng: np.random.Generator) -> Question:
    return Question(
        "A wing section's plunge and pitch modes are at 2.9 and 6.7 Hz in still air. As the airspeed rises toward "
        "flutter, what do their frequencies do?",
        0,
        "They close in, 3.3 and 5.2 Hz at 18 m/s, as the steady lift couples them; one mode's damping reaches zero "
        "at 20.7 m/s, the flutter speed.",
        choices=("They close in", "They move apart", "They stay where they are", "Both fall to zero"),
        why=(
            "",
            "The steady lift couples plunge and pitch, pulling their frequencies together: flutter comes as they "
            "close in.",
            "The airflow adds stiffness and coupling: 2.9 and 6.7 Hz move to 3.3 and 5.2 Hz at 18 m/s.",
            "A frequency falling to zero is divergence, the pitch spring giving out; flutter is two modes closing in.",
        ),
        setup=dict(body=WING, speed=10.0, tab=TAB_ONSET),
        predict=True,
    )


def _mass_balance(rng: np.random.Generator) -> Question:
    return Question(
        "A wing section in steady lift flutters at 21 m/s with its center of mass 0.2 semichords behind the elastic "
        "axis. The center of mass is moved to 0.2 semichords ahead of it. What happens?",
        0,
        "It no longer flutters: the inertia now couples plunge and pitch the other way, and only divergence is "
        "left, at 39 m/s, where the pitch spring gives out. That is mass balance.",
        choices=(
            "It no longer flutters; it only diverges, at 39 m/s",
            "It flutters at a lower speed",
            "Nothing changes",
        ),
        why=(
            "",
            "Moved ahead of the elastic axis, the center of mass couples plunge and pitch the other way, and they no "
            "longer feed each other: that's mass balance.",
            "The center of mass's place sets the inertial coupling between plunge and pitch: moved ahead of the "
            "axis, it stops the flutter.",
        ),
        setup=dict(body=WING, speed=21.0, tab=TAB_ONSET),
        predict=True,
    )


def _onset(t: SelfTrial) -> float:
    p = t.params()
    return Galloping(p.side, p.mass, p.natural_hz, p.zeta).onset


def _scruton_spec(rng: np.random.Generator) -> Question:
    side, fn = pick(rng, (0.1, 0.2)), pick(rng, (1, 2, 3))
    times = pick(rng, (3, 4))
    m0, z0 = 5.0, 0.005
    start = Galloping(side, m0, fn, z0)
    wind = rounded(times * start.onset, 2)
    setup = _section(side, m0, fn, z0, speed=float(wind), tab=TAB_ONSET)
    k, c0 = setup["stiffness"], setup["damping"]
    need = c0 * wind / start.onset  # the damping that puts the onset at the wind
    most = rounded(1.3 * need, 3)
    design = dict(setup, damping=float(rounded(1.1 * need, 4)))

    def goal(t: SelfTrial):
        r = t.resolved()
        assert r.mass is not None and r.stiffness is not None and r.damping is not None, "resolved"
        return (
            kept("Side D", t.side, side, "m"),
            kept("Mass", r.mass, m0, "kg/m"),
            kept("Stiffness", r.stiffness, k, "N/m"),
            at_most("Damping c", r.damping, most, "N·s/m"),
            at_least("The onset U<sub>g</sub>", _onset(t), wind, "m/s"),
        )

    return Question(
        f"A square section {sig(1000 * side, 6)} mm across, {sig(m0, 6)} kg/m on a spring at {sig(fn, 6)} Hz, gallops "
        f"from {number(start.onset)} m/s with its damper's c = {number(c0)} N·s/m (ζ = {sig(z0, 6)}). It must not "
        f"gallop below {number(wind, 2)} m/s. Set its damper, c no more than {number(most, 3)} N·s/m.",
        0,
        f"U<sub>g</sub> = 4mζω<sub>n</sub>/(ρDA<sub>1</sub>) = 2cω<sub>n</sub>/(ρDA<sub>1</sub>) grows in "
        f"proportion to c: it needs c ≥ {number(c0)} × {number(wind, 2)}/{number(start.onset)} = {number(need)} "
        f"N·s/m, {sig(times, 6)} times what it has; c = {sig(design['damping'], 6)} N·s/m gives "
        f"{number(_onset(SelfTrial('', '', **design)))} m/s.",
        setup=setup,
        goal=goal,
        design=design,
    )


PROBLEMS = tuple(
    Problem(key, title, "self_excited_page", f"See {page_link('self_excited_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("belt-onset", "Where stick-slip stops", "friction", "Friction on a belt", _belt_onset),
        ("belt-zeta", "A block on a belt", "friction", "Friction on a belt", _belt_zeta),
        ("vdp-amplitude", "A limit cycle's size", "vdp", "Van der Pol", _vdp_amplitude),
        ("vdp-growth", "Growing from rest", "hopf", "Hopf bifurcation and limit cycles", _vdp_growth),
        ("galloping-onset", "Galloping's onset", "galloping", "Galloping", _galloping_onset),
        ("galloping-damping", "Damping against galloping", "galloping", "Galloping", _galloping_damping),
        ("lock-in", "Where lock-in comes", "viv", "Vortex-induced vibration", _lock_in),
        ("divergence", "Divergence", "flutter", "Flutter", _divergence),
        ("double-eps", "Predict: twice ε", "vdp", "Van der Pol", _double_eps),
        ("faster-belt", "Predict: a faster belt", "friction", "Friction on a belt", _faster_belt),
        ("heavier", "Predict: a heavier section", "galloping", "Galloping", _heavier),
        ("past-lock-in", "Predict: past lock-in", "viv", "Vortex-induced vibration", _past_lock_in),
        ("coalescence", "Predict: toward flutter", "flutter", "Flutter", _coalescence),
        ("mass-balance", "Predict: mass balance", "flutter", "Flutter", _mass_balance),
        ("scruton-spec", "Spec: damping against galloping", "galloping", "Galloping", _scruton_spec),
    )
)

NOTES_HTML = load_notes("self_excited", figures=self_excited_figures.FIGURES, trials=trials_html(TRIALS))
