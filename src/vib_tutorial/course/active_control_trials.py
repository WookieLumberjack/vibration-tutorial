"""Active control's course content (#478 Phase 5): its Things to try, practice problems, tips and notes.

The trials and problems are `view_models/active_control.ControlState`s, on the uniform chain (four 1 kg masses on
400 N/m springs with 2 N·s/m dampers) but for the skyhook's, a machine on a mount (one 1 kg mass on 400 N/m), and
the opening, which leaves the chain to the page. A trial sets the chain running and, with a tap as its disturbance,
taps the tip; its note's numbers are the closed loop's exact ones, which its ring lands.

Working on it: `tests/test_control_view.py` checks the trials' notes, `tests/test_practice.py` the problems,
`tests/numbers/test_numbers_active_control.py` the notes' numbers.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.active_control import POSITION, Controller, closed_loop, max_real, oscillating_poles, skyhook
from ..core.model import ChainSystem
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, kept, number, pick
from ..view_models.active_control import FLOOR, SINE, TAB_DAMPING, TAB_LOCUS, TAB_RESPONSE, ControlState
from ..view_models.chain_state import elements
from ..view_models.text import number as sig
from . import active_control_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TWO_PI = 2.0 * math.pi
UNIFORM = ChainSystem.uniform(4)
UNIFORM_FIELDS = elements(UNIFORM)
MACHINE = ChainSystem(np.array([1.0]), np.array([400.0]), np.array([4.0]))  # ζ = 0.1 on its mount
SPEC_GAINS = np.geomspace(0.1, 2000.0, 300)


def _trial(name: str, note: str, system: ChainSystem = UNIFORM, **fields) -> ControlState:
    return ControlState(name, note, **fields).with_system(system)


TRIALS = (
    _trial(
        "Velocity feedback at the tip",
        "The uniform chain (four 1 kg masses, 400 N/m), a velocity sensor and a force actuator both on "
        "<m>m<sub>4</sub></m>, <m>u</m> = −<m>k<sub>v</sub>ẋ<sub>4</sub></m> with <m>k<sub>v</sub></m> = 20 N·s/m: an active damper to the "
        "ground. Tap the chain and <then>every mode rings down faster, mode 1 most (<m>ζ</m> from 1.74 % to 71.9 %). For "
        "light gain each mode gains Δ<m>ζ</m> = <m>k<sub>v</sub>φ<sub>r</sub></m>(4)²/2<m>ω<sub>r</sub></m>, so the modes that "
        "move the tip most are damped most. Tap again at other gains to build the Damping tab's curves.",
    ),
    _trial(
        "Position instead",
        "The same loop feeding back <m>m<sub>4</sub></m>'s displacement, <m>u</m> = −<m>k<sub>p</sub>x<sub>4</sub></m> with "
        "<m>k<sub>p</sub></m> = 40 N/m: a spring to the ground, not a damper. The modes move up (mode 1 from 1.105 to 1.280 Hz), "
        "and mode 1's damping ratio even falls a little (1.74 to 1.52 %), so it rings down about as slowly as before: "
        "the force is in phase with the displacement, so over a cycle it does no work. That's why vibration is damped "
        "by feeding back velocity. (Far stiffer, the spring reshapes the modes so the chain's own dampers work harder "
        "in mode 1: try 400 N/m.)",
        law=POSITION,
        gain=40.0,
        predict=Prediction(
            "The actuator at the tip pushes in proportion to the tip's displacement instead of its velocity. Tapped, "
            "how does the chain ring?",
            (
                "It rings down much faster",
                "It goes unstable",
                "Its frequencies rise, and it rings down about as slowly as before",
            ),
            2,
            why=(
                "A force in phase with the displacement does no work over a cycle: it adds stiffness, not damping.",
                "A force against the displacement is a spring to the ground: stiffer, and as stable as before.",
                "",
            ),
        ),
    ),
    _trial(
        "A high gain",
        "Collocated feedback is stable at any gain, but more isn't better. At <m>k<sub>v</sub></m> = 200 N·s/m mode 1 has turned "
        "overdamped (its pole on the real axis, near 26 N·s/m), and a tap rings at three lightly damped frequencies: "
        "the actuator holds <m>m<sub>4</sub></m> nearly still, and the chain vibrates around it as the chain with "
        "<m>m<sub>4</sub></m> fixed (2.435, 4.499 and 5.881 Hz at 6.62, 7.96 and 9.44 %). Each mode's damping has an "
        "optimum gain, as a damper between two points does.",
        gain=200.0,
        predict=Prediction(
            "Collocated velocity feedback at the tip, its gain raised far past 20 N·s/m. What happens to the higher "
            "modes' damping?",
            (
                "The loop goes unstable",
                "It stays where it was",
                "It keeps growing",
                "It falls again",
            ),
            3,
            why=(
                "A collocated velocity loop is stable at any gain: it only ever takes energy out.",
                "Past the optimum the actuator holds m4 almost still, and the chain rings around it with that point "
                "fixed: lightly damped again.",
                "Each mode's damping has an optimum gain. Far past it the actuator pins m4, and the chain rings "
                "around it, lightly damped.",
                "",
            ),
        ),
    ),
    _trial(
        "Sensor and actuator apart",
        "Sensor on <m>m<sub>1</sub></m>, actuator on <m>m<sub>4</sub></m>, <m>k<sub>v</sub></m> = 20 N·s/m, the actuator "
        "limited to 5 N. In mode 1 the two move together, so mode 1 is damped; in mode 2 they move against each "
        "other, so the feedback pushes with the motion: its <m>ζ</m> is −10.3 %, unstable (from 6.1 N·s/m). The tap's "
        "ring grows at mode 2's 3.183 Hz until the actuator pushes its 5 N (1.5 s in), then holds a limit cycle, the "
        "tip swinging 54 mm. Control designed for one mode spills over into the others.",
        sensor=0,
        actuator=3,
        limit=5.0,
        tab=TAB_LOCUS,
        predict=Prediction(
            "Velocity measured at m1, the force on m4, k<sub>v</sub> = 20 N·s/m. Tapped, what does the chain do?",
            (
                "It rings down, mode 1 damped and the rest as before",
                "It rings down faster in every mode",
                "One mode grows, until the actuator can push no harder",
            ),
            2,
            why=(
                "Mode 1 is damped, but in mode 2 m1 and m4 move against each other, so the force feeds that mode.",
                "Measured at m1 and pushed at m4, the force opposes the motion only where they move together; in "
                "mode 2 they move against each other.",
                "",
            ),
        ),
    ),
    _trial(
        "Actuator lag",
        "Back to collocated, but the sensor filter and the actuator each lag by <m>τ</m> = 20 ms, the gain "
        "100 N·s/m, the actuator limited to 5 N. At high frequency the two lags turn the force by 180°, and the "
        "feedback that damped now feeds the motion: the loop is unstable above 96 N·s/m (with 10 ms, 200), a pole at "
        "8.621 Hz with <m>ζ</m> −0.63 %. Tapped, it rings at 8.5 Hz and never dies away. Every real loop has lag, so "
        "collocation alone doesn't guarantee stability.",
        lag_ms=20.0,
        gain=100.0,
        limit=5.0,
        tab=TAB_LOCUS,
        predict=Prediction(
            "Collocated again, but the sensor filter and the actuator each lag by 20 ms, k<sub>v</sub> = 100 N·s/m. Tapped, does it "
            "ring down?",
            (
                "Yes: a collocated loop always takes energy out",
                "No: one mode keeps ringing, fed by the loop",
            ),
            1,
            why=(
                "Only without lag. The two 20 ms lags turn the force by 180° at high frequency, and the feedback "
                "feeds the motion: unstable above 96 N·s/m.",
                "",
            ),
        ),
    ),
    _trial(
        "A hard tap",
        "Collocated at 20 N·s/m again, but the actuator can push only 0.05 N, and the tap asks it for 1 N "
        "(20 N·s/m × the tip's 0.05 m/s). <then>For the first 1.5 s it pushes its limit, a constant force against the motion "
        "like the Single oscillator's Coulomb friction, and the loop is open: at 1 s the tip still swings 1.7 mm, "
        "where with no limit it swings 0.1 mm. Once the swing is small enough the loop closes and the ring dies as "
        "fast as before. A loop designed for small motion damps a big one less.",
        limit=0.05,
    ),
    _trial(
        "Active against a tuned mass damper",
        "A Den Hartog tuned mass damper hung on <m>m<sub>4</sub></m> with 5 % of mode 1's modal mass there (116 g), "
        "the loop off, the tip driven by a sine near mode 1. Sweep: <then>the absorber cuts the tip's receptance peak from "
        "0.257 to 0.051 m/N. Switch the loop on at 2.3 N·s/m and take the absorber off: velocity feedback does the "
        "same (0.051 m/N), and ten times the gain does much better and damps every mode, not just the one the "
        "absorber is tuned to; but it needs power, a sensor and a stable loop.",
        gain=2.3,
        on=False,
        absorber=True,
        kind=SINE,
        hz=1.105,
        tab=TAB_RESPONSE,
    ),
    _trial(
        "Skyhook on a shaking floor",
        "A machine on a mount: one 1 kg mass on 400 N/m with a 4 N·s/m damper (<m>ζ</m> = 0.1), the floor shaking "
        "under it. The passive damper trades the resonance peak (5.1) against isolation above √2 "
        "<m>f<sub>n</sub></m> (at 5 <m>f<sub>n</sub></m>, 15.9 Hz: 0.0589); raise it to 20 N·s/m and the isolation "
        "there worsens to 0.208. Velocity feedback of the machine's own motion pushes against an inertial frame "
        "(a skyhook damper): at 20 N·s/m (<m>ζ<sub>sky</sub></m> = 0.5) it caps the peak at 1.05 and leaves the "
        "isolation at 5 <m>f<sub>n</sub></m> as it was (0.0572).",
        system=MACHINE,
        sensor=0,
        actuator=0,
        on=False,
        kind=FLOOR,
        hz=15.915,
        tab=TAB_RESPONSE,
        predict=Prediction(
            "A machine on a mount over a vibrating floor, its passive damper raised from ζ = 0.1 to 0.5. What happens"
            " to the isolation at 5 times its natural frequency?",
            (
                "It stays the same",
                "It gets better",
                "It gets worse",
            ),
            2,
            why=(
                "Above √2 f<sub>n</sub> the damper's force grows with the damping, so more of the floor's motion "
                "comes through.",
                "Damping helps only near resonance. Above √2 f<sub>n</sub> the damper to the floor carries the "
                "floor's motion through, more of it the more damping.",
                "",
            ),
        ),
    ),
)

OPENING = ControlState("", "")


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
def _least_damped(system: ChainSystem, ctrl: Controller) -> float:
    """The closed loop's least damped oscillating pole's ζ; −inf if the loop is unstable."""
    A = closed_loop(system, ctrl)[0]
    if max_real(A) >= 0:
        return -math.inf
    return min((p.zeta for p in oscillating_poles(A)), default=math.inf)


def _one_mass(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (1, 2, 5, 10)), pick(rng, (100, 400, 1000, 4000))
    g = pick(rng, (2, 5, 10, 20))
    zeta = g / (2 * math.sqrt(k * m))
    return Question(
        f"A {sig(m, 6)} kg mass on a {sig(k, 6)} N/m spring, undamped, with a velocity sensor and a force actuator on it: "
        f"u = −k<sub>v</sub>ẋ with k<sub>v</sub> = {sig(g, 6)} N·s/m. What damping ratio does the loop give it?",
        100 * zeta,
        f"Collocated velocity feedback is a damper of c = k<sub>v</sub> to the ground: ζ = k<sub>v</sub>/2√(km) = {sig(g, 6)}/(2√({number(k * m)})) "
        f"= {number(100 * zeta)} %.",
        unit="%",
        setup=dict(masses=(m,), springs=(k,), dampers=(0.0,), sensor=0, actuator=0, gain=g, tab=TAB_DAMPING),
    )


def _position(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (1, 2, 5)), pick(rng, (100, 400, 1000))
    g = pick(rng, (100, 200, 400, 800))
    f = math.sqrt((k + g) / m) / TWO_PI
    return Question(
        f"A {sig(m, 6)} kg mass on a {sig(k, 6)} N/m spring, with a displacement sensor and a force actuator on it: "
        f"u = −k<sub>p</sub>x with k<sub>p</sub> = {sig(g, 6)} N/m. At what frequency does it ring?",
        f,
        f"Position feedback is a spring of k<sub>p</sub> to the ground, beside k: f = √((k + k<sub>p</sub>)/m)/2π = "
        f"√({number(k + g)}/{sig(m, 6)})/2π = {number(f)} Hz. It changes the frequency, not the damping.",
        unit="Hz",
        setup=dict(
            masses=(m,), springs=(k,), dampers=(0.0,), sensor=0, actuator=0, law=POSITION, gain=g, tab=TAB_DAMPING
        ),
    )


def _modal_estimate(rng: np.random.Generator) -> Question:
    a = int(pick(rng, (1, 2, 4)))
    r = int(pick(rng, (1, 2, 3, 4)))
    g = pick(rng, (0.5, 1, 2, 5))
    w, phi = UNIFORM.modes("rad/s")
    f, shape = round(float(w[r - 1]) / TWO_PI, 3), round(abs(float(phi[a - 1, r - 1])), 3)
    dz = g * shape * shape / (2 * TWO_PI * f)
    return Question(
        f"The uniform chain (four 1 kg masses, 400 N/m): mode {r} is at {sig(f, 6)} Hz, and its mass-normalized shape is "
        f"{sig(shape, 6)} at m{a} (in kg<sup>−½</sup>). Collocated velocity feedback at m{a}, k<sub>v</sub> = {sig(g, 6)} N·s/m: how much "
        f"damping does mode {r} gain, by the light-gain estimate?",
        100 * dz,
        f"Δζ<sub>r</sub> = k<sub>v</sub>φ<sub>r</sub>(a)²/2ω<sub>r</sub> = {sig(g, 6)} × {sig(shape, 6)}²/(2 × 2π × {sig(f, 6)}) = "
        f"{number(100 * dz)} %: the modes that move m{a} most gain most.",
        unit="%",
        setup=dict(**UNIFORM_FIELDS, sensor=a - 1, actuator=a - 1, gain=g, tab=TAB_DAMPING),
    )


def _spillover(rng: np.random.Generator) -> Question:
    sensor = int(pick(rng, (1, 2)))
    g = pick(rng, (2, 5, 10, 20))
    w, phi = UNIFORM.modes("rad/s")
    sign = 1.0 if phi[0, 1] > 0 else -1.0  # quoted with m1 moving positive
    f = round(float(w[1]) / TWO_PI, 3)
    ps, pa = round(sign * float(phi[sensor - 1, 1]), 3), round(sign * float(phi[3, 1]), 3)
    loss = -g * ps * pa / (2 * TWO_PI * f)
    return Question(
        f"The uniform chain's mode 2 is at {sig(f, 6)} Hz, its mass-normalized shape {sig(ps, 6)} at m{sensor} and {sig(pa, 6)} at m4. "
        f"Velocity measured at m{sensor} is fed back as a force on m4, k<sub>v</sub> = {sig(g, 6)} N·s/m. By how much does the light-gain "
        "estimate lower mode 2's damping ratio?",
        100 * loss,
        f"Δζ = k<sub>v</sub>φ(a)φ(s)/2ω = {sig(g, 6)} × ({sig(pa, 6)}) × {sig(ps, 6)}/(2 × 2π × {sig(f, 6)}) = −{number(100 * loss)} %: in mode 2 the two "
        "masses move against each other, so the force pushes with m4's motion and feeds the mode energy (spillover).",
        unit="%",
        setup=dict(**UNIFORM_FIELDS, sensor=sensor - 1, actuator=3, gain=g, limit=5.0, tab=TAB_LOCUS),
    )


def _den_hartog(rng: np.random.Generator) -> Question:
    mu = pick(rng, (0.01, 0.02, 0.05, 0.1))
    zeta = math.sqrt(3 * mu / (8 * (1 + mu) ** 3))
    return Question(
        f"A tuned mass damper with {sig(mu, 6)} of its mode's modal mass. What damping ratio does Den Hartog's tuning give "
        "it?",
        100 * zeta,
        f"ζ = √(3μ/8(1 + μ)³) = √(3 × {sig(mu, 6)}/(8 × {number((1 + mu) ** 3, 4)})) = {number(100 * zeta)} %, with the "
        f"absorber tuned to f/(1 + μ) = {number(1 / (1 + mu), 4)} f.",
        unit="%",
        setup=dict(**UNIFORM_FIELDS, absorber=True, ratio=mu, on=False, kind=SINE, tab=TAB_RESPONSE),
    )


def _skyhook(rng: np.random.Generator) -> Question:
    zs, r = pick(rng, (0.2, 0.5, 0.7, 1)), pick(rng, (1, 2, 3, 5))
    t = float(skyhook(np.array([r]), 0.1, zs)[1][0])
    return Question(
        f"A machine on a spring mount, with a skyhook damper of ζ<sub>sky</sub> = {sig(zs, 6)}. Leaving out its passive damper, what "
        f"is its transmissibility from the floor at {sig(r, 6)} times its natural frequency?",
        t,
        f"|X/Y| = 1/|1 − r² + 2iζr| = 1/√(({number(1 - r * r)})² + ({number(2 * zs * r)})²) = {number(t)}: the "
        "skyhook damper pushes against the sky, so it never carries the floor's motion through.",
        setup=dict(
            masses=(1.0,),
            springs=(400.0,),
            dampers=(0.0,),
            sensor=0,
            actuator=0,
            gain=40.0 * zs,
            kind=FLOOR,
            hz=round(r * 20.0 / TWO_PI, 3),
            tab=TAB_RESPONSE,
        ),
    )


def _lag_phase(rng: np.random.Generator) -> Question:
    tau, f = pick(rng, (5, 10, 20)), pick(rng, (5, 10, 20, 50))
    phase = 2 * math.degrees(math.atan(TWO_PI * f * tau / 1000))
    return Question(
        f"A loop has two first-order lags, each τ = {sig(tau, 6)} ms. How far do they turn the feedback's phase at {sig(f, 6)} Hz?",
        phase,
        f"Each lag 1/(1 + iωτ) turns it by arctan(ωτ) = arctan(2π × {sig(f, 6)} × {sig(tau / 1000, 6)}) = "
        f"{number(phase / 2)}°, so the two by {number(phase)}°. Near 180° the force that should oppose the velocity "
        "helps it.",
        unit="°",
        tolerance=0.01,
        setup=dict(**UNIFORM_FIELDS, lag_ms=tau, gain=100.0, limit=5.0, tab=TAB_LOCUS),
    )


def _too_much_gain(rng: np.random.Generator) -> Question:
    return Question(
        "Collocated velocity feedback at the uniform chain's tip: the gain is raised from 20 to 2000 N·s/m. What "
        "happens to the higher modes' damping?",
        0,
        "It falls again: the actuator holds m4 nearly still, and the chain vibrates round it as the chain with m4 "
        "fixed, lightly damped. Each mode's damping has an optimal gain, as a damper's does.",
        choices=("It falls again", "It keeps growing", "It stays where it was at 20 N·s/m", "The loop goes unstable"),
        why=(
            "",
            "At a very high gain the actuator holds m4 nearly still, and the chain vibrates round it, lightly "
            "damped: each mode's damping has an optimal gain.",
            "The damping does change with the gain: it rises to an optimum, then falls as the actuator pins m4.",
            "Collocated velocity feedback with no lag only takes energy out, at any gain: it can't go unstable.",
        ),
        setup=dict(**UNIFORM_FIELDS, gain=2000.0, tab=TAB_DAMPING),
        predict=True,
    )


def _non_collocated(rng: np.random.Generator) -> Question:
    return Question(
        "The uniform chain: velocity measured at m1, the force on m4, k<sub>v</sub> = 20 N·s/m. What does the loop do?",
        0,
        "It goes unstable (from 6.1 N·s/m): in mode 2 m1 and m4 move against each other, so the force feeds mode 2 "
        "energy faster than its damping takes it out.",
        choices=("It goes unstable", "It damps every mode", "It damps mode 1 only, the rest unchanged"),
        why=(
            "",
            "Measured at m1 and pushed at m4, the force works against the motion only where they move together; in "
            "mode 2 they move against each other, and it feeds that mode.",
            "It does damp mode 1, but in mode 2 m1 and m4 move against each other, so the force feeds that mode, "
            "past its damping from 6.1 N·s/m.",
        ),
        setup=dict(**UNIFORM_FIELDS, sensor=0, actuator=3, gain=20.0, limit=5.0, tab=TAB_LOCUS),
        predict=True,
    )


def _lagged(rng: np.random.Generator) -> Question:
    return Question(
        "Collocated velocity feedback at the uniform chain's tip, k<sub>v</sub> = 100 N·s/m, with two 20 ms lags in the loop. "
        "Stable?",
        0,
        "No: above 96 N·s/m the two lags turn the force far enough at a high mode that it feeds the motion. "
        "Collocation alone doesn't guarantee stability; lag limits the gain.",
        choices=("No, it's unstable", "Yes: collocated loops are stable at any gain"),
        why=(
            "",
            "Collocation guarantees stability only with no lag in the loop: two 20 ms lags turn the force at a high "
            "mode until it feeds the motion, above 96 N·s/m.",
        ),
        setup=dict(**UNIFORM_FIELDS, gain=100.0, lag_ms=20.0, limit=5.0, tab=TAB_LOCUS),
        predict=True,
    )


def _passive_damping(rng: np.random.Generator) -> Question:
    low, high = skyhook(np.array([5.0]), 0.1, 0.0)[0][0], skyhook(np.array([5.0]), 0.5, 0.0)[0][0]
    return Question(
        "A passive isolator's damper (to the floor) goes from ζ = 0.1 to 0.5. What happens to its transmissibility at "
        "5 times its natural frequency?",
        0,
        f"It gets worse, {number(float(low))} to {number(float(high))}: above √2 f<sub>n</sub> the damper carries the "
        "floor's motion through. A skyhook damper doesn't.",
        choices=("It gets worse", "It gets better", "It stays the same"),
        why=(
            "",
            "Damping helps only near resonance. Above √2 f<sub>n</sub> the damper to the floor carries the floor's "
            "motion through, more of it the more damping.",
            "Above √2 f<sub>n</sub> the damper's force grows with the damping, so more of the floor's motion comes "
            "through.",
        ),
        setup=dict(masses=(1.0,), springs=(400.0,), dampers=(20.0,), on=False, kind=FLOOR, hz=15.915, tab=TAB_RESPONSE),
        predict=True,
    )


def _gain_spec(rng: np.random.Generator) -> Question:
    a = int(pick(rng, (2, 4)))
    lag = pick(rng, (0, 5, 10))  # ms
    z = np.array([_least_damped(UNIFORM, Controller(a - 1, a - 1, float(g), lag / 1000)) for g in SPEC_GAINS])
    best = int(np.argmax(z))
    target = round(0.9 * float(z[best]), 3)
    design = round(float(SPEC_GAINS[best]), 2)
    window = SPEC_GAINS[z >= target]

    def goal(t: ControlState):
        system = t.system()
        n = system.n
        sensor, actuator = min(t.sensor % n, n - 1), min(t.actuator % n, n - 1)
        least = _least_damped(system, Controller(sensor, actuator, t.gain, t.lag_ms / 1000, t.law)) if t.on else 0.0
        return (
            Requirement("The uniform four-mass chain", f"{n} masses", n == 4 and system.same_as(UNIFORM)),
            kept("The sensor's mass", sensor + 1, a),
            kept("The actuator's mass", actuator + 1, a),
            Requirement("Velocity feedback", t.law, t.law != POSITION),
            kept("The lags", t.lag_ms, lag, "ms")
            if lag
            else Requirement("No lag", f"{number(t.lag_ms)} ms", t.lag_ms == 0),
            Requirement(
                "The loop on, stable", "yes" if t.on and math.isfinite(least) else "no", t.on and math.isfinite(least)
            ),
            at_least("The least damped mode's ζ", 100 * least, 100 * target, "%"),
        )

    lagged = f", with two {sig(lag, 6)} ms lags in the loop" if lag else ""
    return Question(
        f"The uniform chain (four 1 kg masses, 400 N/m, 2 N·s/m dampers), collocated velocity feedback at m{a}{lagged}. "
        f"Choose the gain so that every mode still oscillating has ζ ≥ {number(100 * target)} %.",
        0,
        f"Too little gain leaves mode 1 lightly damped; too much pins m{a}, and the chain vibrates round it, lightly "
        f"damped again. The least damped mode's ζ peaks at {number(100 * float(z[best]))} % near k<sub>v</sub> = {number(design)} "
        f"N·s/m; anything from about {number(float(window.min()))} to {number(float(window.max()))} N·s/m meets it.",
        setup=dict(**UNIFORM_FIELDS, sensor=a - 1, actuator=a - 1, gain=0.5, lag_ms=float(lag), tab=TAB_DAMPING),
        goal=goal,
        design=dict(**UNIFORM_FIELDS, sensor=a - 1, actuator=a - 1, gain=design, lag_ms=float(lag), tab=TAB_DAMPING),
    )


PROBLEMS = tuple(
    Problem(key, title, "active_control_page", f"See {page_link('active_control_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("one-mass", "An active damper", "feedback", "Feedback", _one_mass),
        ("position", "Position feedback", "position", "Velocity or position?", _position),
        ("modal-estimate", "A mode's added damping", "feedback", "Feedback", _modal_estimate),
        ("spillover", "Spillover", "collocation", "Collocation and spillover", _spillover),
        ("den-hartog", "A TMD's damping", "tmd", "Active or passive?", _den_hartog),
        ("skyhook", "Skyhook isolation", "skyhook", "Skyhook", _skyhook),
        ("lag-phase", "Two lags' phase", "lag", "Lag", _lag_phase),
        ("too-much-gain", "Predict: too much gain", "feedback", "Feedback", _too_much_gain),
        (
            "non-collocated",
            "Predict: sensor and actuator apart",
            "collocation",
            "Collocation and spillover",
            _non_collocated,
        ),
        ("lagged", "Predict: a lagging loop", "lag", "Lag", _lagged),
        ("passive-damping", "Predict: more passive damping", "skyhook", "Skyhook", _passive_damping),
        ("gain-spec", "Spec: the gain", "feedback", "Feedback", _gain_spec),
    )
)

TIPS = {
    "sensor": "<p>The mass whose motion is measured. Or click the diamond above a mass on the chain.</p>",
    "actuator": "<p>The mass the actuator pushes on, against the ground. Or click the triangle under a mass.</p>",
    "law": "<p>What's fed back: the sensor's velocity (u = −k<sub>v</sub>ẋ, a damper) or its displacement (u = −k<sub>p</sub>x, a "
    "spring).</p>",
    "gain": "<p>The gain: u = −k<sub>v</sub>ẋ (k<sub>v</sub> in N·s/m, a damper's units) or −k<sub>p</sub>x (k<sub>p</sub> in N/m). It changes as the chain runs.</p>",
    "lag": "<p>The time constant of each of two first-order lags in the loop (a sensor filter and the actuator). "
    "0: ideal.</p>",
    "limit": "<p>The most the actuator can push. Asked for more, it pushes this, and the loop is open until the "
    "force asked for comes back inside it. 0: no limit.</p>",
    "on": "<p>The loop on or off as the chain runs. Off, the actuator pushes nothing.</p>",
    "kind": "<p>What disturbs the chain: a tap (click a mass, or Tap), a sine force on a mass, or the floor "
    "shaking under the first spring.</p>",
    "mass": "<p>Where the sine force acts, and where Tap strikes.</p>",
    "hz": "<p>The sine's (or the floor's) frequency. Dwell to land a point on the Response tab.</p>",
    "element": "<p>The mass, spring and damper the boxes below set. Click a mass's handle on the chain to pick it.</p>",
    "element_m": "<p>The picked mass. It changes as the chain runs, keeping its momentum.</p>",
    "element_k": "<p>The spring below the picked mass (between it and the one before, or the wall).</p>",
    "element_c": "<p>The damper below the picked mass.</p>",
    "out": "<p>The mass whose response the Response tab measures, and the trace shows.</p>",
    "absorber": "<p>Hang a Den Hartog tuned mass damper on the actuator's mass, tuned to mode 1.</p>",
    "ratio": "<p>The absorber's mass, as a share of mode 1's modal mass at the actuator's mass.</p>",
    "whole": "<p>Draw the whole locus, the gain from 0 up, not just the gains you've set.</p>",
}
CHAIN_TIP = (
    "<p>The chain running with its loop. The diamond above a mass is the sensor, the triangle under one the "
    "actuator: click another mass's to move it. The arrow is the actuator's push (red while it pushes its limit). "
    "Click a mass to tap it; drag a handle to change a mass, spring or damper as it runs.</p>"
)
FORCES_TIP = (
    "<p>The forces on the actuator's mass now: its springs', its dampers', the absorber's, the sine's, and the "
    "actuator's push.</p>"
)
TRACE_TIP = (
    "<p>The watched mass's displacement and the sensor's, and below them the actuator's push, the last seconds. A "
    "change is marked.</p>"
)
DAMPING_TIP = (
    "<p>Each tap's ring split into its poles: each pole's damping ratio at the gain it was tapped at (dots). Once one "
    "has landed, each mode's exact ζ against the gain (lines); a line that ends has turned overdamped.</p>"
)
LOCUS_TIP = (
    "<p>The closed loop's poles: open circles the chain's own, large dots at the gain set (drag one along its path "
    "to set the gain), small dots the gains you've set since the last change. Right of Re λ = 0 is unstable.</p>"
)
RESPONSE_TIP = (
    "<p>The response at the watched mass over the force (or over the floor's motion), measured by dwelling: a point "
    "each time the swing settles. The lines are the exact responses: no control, the loop, the absorber.</p>"
)

NOTES_HTML = load_notes("active_control", figures=active_control_figures.FIGURES, trials=trials_html(TRIALS))
