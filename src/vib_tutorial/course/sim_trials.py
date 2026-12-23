"""The Simulation page's Things to try, its practice problems and its notes, Qt-free (#478 item 9).

Each trial sets up the chain and the controls, and says what to look for: a `SimTrial`, the page's state
(`view_models/simulation.py`), which `SimulationPage.apply_trial` sets up. The Theory tab (`NOTES_HTML`, gathered
without Qt: `links.NOTES_MODULES`) lists the same notes. `tests/numbers/test_numbers_background.py` checks their numbers,
`tests/test_practice.py` the problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import ChainSystem, ForceKind
from ..core.modal import frf, modal_analysis
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded
from ..view_models.simulation import Method, SimTrial, chain
from ..view_models.text import number as sig
from . import background_figures
from .links import load_notes, page_link
from .trials_text import trials_html

__all__ = ["COUPLING_TIP", "NOTES_HTML", "PROBLEMS", "TRIALS", "SimTrial", "chain"]

TWO_PI = 2.0 * math.pi


TRIALS = (
    SimTrial(
        "Resonance building up",
        "A harmonic force on <m>m<sub>4</sub></m>, tuned to mode 1 (1.11 Hz). The swing grows over a few of the "
        "mode's time constants, <m>1/ζω</m> = 8.3 s, to a steady amplitude where the dampers take out what the force puts in. "
        "The Frequency response tab marks the drive (dashed) on the peak.",
        tune=1,
        apply=True,
        window=30.0,
    ),
    SimTrial(
        "Proportional damping: mode 3 released",
        "Every damper is 0.005 times its spring (<m>C = βK</m>), the default chain. Mode 3 is released at 0.25× "
        "speed: it decays in one clean shape, only its curve moves in modal coordinates, and it keeps 100% "
        "of the energy (Energy: by mode) while the total decays.",
        coords="Modal",
        by_mode=True,
        speed=0.25,
        window=2.05,
        release=2,
        predict=Prediction(
            "The default chain, every damper in proportion to its spring (C = βK), let go in mode 3's shape. What do "
            "the other modes do as it decays?",
            (
                "They stay still",
                "They decay along with it",
                "They pick up energy from mode 3",
            ),
            0,
            why=(
                '',
                'They have nothing to decay: with C = βK the damping is diagonal in the modes, so mode 3 released stays alone, the others at rest.',
                "Only a damping matrix that isn't diagonal in the modes passes energy between them. C = βK is.",
            ),
        ),
    ),
    SimTrial(
        "Non-proportional damping: mode 3 released",
        "<m>c<sub>1</sub></m> = 15 N·s/m, the other dampers at 2. The note under the modal table says "
        "non-proportional, and <m>ζ</m> modal and <m>ζ</m> exact separate. Mode 3's real shape is no longer an exact mode of the damped chain: "
        "released, it feeds modes 1 and 2, and within a second most of the energy left is in mode 1, which "
        "keeps ringing after mode 3 has died away.",
        damping=((0, 15.0),),
        coords="Modal",
        by_mode=True,
        speed=0.25,
        window=2.05,
        release=2,
        predict=Prediction(
            "Only the first damper made strong (c₁ = 15 N·s/m, the others 2), and mode 3's shape let go. What do "
            "modes 1 and 2 do?",
            (
                "They stay still",
                "They lose energy to mode 3",
                "They pick up energy from mode 3",
            ),
            2,
            why=(
                'That holds for proportional damping. One strong damper makes φᵀCφ non-diagonal, and its terms off the diagonal pass energy between the modes.',
                'They start with none to lose: only mode 3 was released.',
                '',
            ),
        ),
    ),
    SimTrial(
        "A complex mode, released",
        "<m>c<sub>1</sub></m> = 15 again, with Method → State-space: the table lists <m>2N</m> eigenvalues in "
        "conjugate pairs. Mode 3's <m>λ</m> is released with its velocities as well as its displacements, so it stays in one shape as it "
        "decays. The arrows in the complex plane fan out (phases other than 0° and 180°), and the shape never "
        "passes through zero everywhere at once. Release <m>λ*</m> instead: the motion is the same.",
        damping=((0, 15.0),),
        state_space=True,
        speed=0.25,
        window=2.12,
        release=4,
        animate=True,
    ),
    SimTrial(
        "An overdamped pair (c1 = 200)",
        "A damper so strong that one pair of eigenvalues turns into two real ones, one slow and one very "
        "fast, listed with their time constants instead of a frequency. There are still <m>2N</m> in all.",
        damping=((0, 200.0),),
        state_space=True,
    ),
    SimTrial(
        "One damper, from nothing to rigid",
        "The Damping tab, with damper 1 picked: it joins <m>m<sub>1</sub></m> to the wall. Change "
        "<m>c<sub>1</sub></m> in the chain's boxes, 0.5, 2, 5, 15, 50, 200 and 1000 N·s/m, as the chain runs: each "
        "value lands every mode's damping ratio. At first each mode's <m>ζ</m> climbs with "
        "<m>c<sub>1</sub></m>; then it falls back, as the damper holds <m>m<sub>1</sub></m> to the wall. Then "
        "<i>Show the curves</i>.",
        damping_tab=True,
        tune=1,
        apply=True,
    ),
    SimTrial(
        "A stiff damper between two masses",
        "<m>c<sub>3</sub></m> = 1000 N·s/m holds <m>m<sub>2</sub></m> and <m>m<sub>3</sub></m> together: the "
        "modes are a 3-mass chain's with a 2 kg mass in the middle, 1.21, 3.77 and 4.98 Hz, and the Modal "
        "analysis tab's <m>f<sub>d</sub></m> are within 0.4 % of them. Each is damped only by the other dampers. "
        "Bring <m>c<sub>3</sub></m> down to see the damping come back, and peak.",
        damping=((2, 1000.0),),
        damping_tab=True,
        swept=2,
        curves=True,
        predict=Prediction(
            "Damper 3 joins m2 and m3. Made very stiff, 1000 N·s/m, what do the chain's modes do?",
            (
                "They die out at once: the damper takes all the motion",
                "They become a 3-mass chain's, with m2 and m3 moving as one, lightly damped",
                "They are the undamped chain's, from 1.105 to 5.982 Hz, heavily damped",
            ),
            1,
            why=(
                "A damper only takes energy while its ends move apart. Stiff, it lets them barely move apart, so it "
                "takes almost none.",
                "",
                "The stiff damper changes the chain: its two masses move as one, so there are three modes, at new "
                "frequencies, and the damper hardly damps them.",
            ),
        ),
    ),
    SimTrial(
        "Friction: a straight-line decay",
        "One mass with 0.5 N of friction and a damper too weak to matter (0.01 N·s/m), released from 20 mm. "
        "Each cycle it loses the same "
        "<m>4F<sub>f</sub>/k</m> = 5 mm, not the same fraction: after four cycles (1.3 s) it sticks, at rest. The "
        "modal table's ζ friction column is the equivalent viscous damping at the release amplitude.",
        n=1,
        damping=((0, 0.01),),
        friction=0.5,
        window=2.0,
        release=0,
    ),
    SimTrial(
        "A chirp through the modes",
        "A sweep from 2 to 7 Hz over 40 s at <m>m<sub>4</sub></m>, in modal coordinates: mode 1 rings from the switch-on and "
        "decays, then modes 2, 3 and 4 swell in turn as the sweep passes them. Sweep faster (Sweep time) and "
        "the peaks come later and lower.",
        coords="Modal",
        kind=ForceKind.CHIRP,
        sweep=(2.0, 7.0, 40.0),
        apply=True,
        window=40.0,
        frf_tab=True,
    ),
    SimTrial(
        "Ground motion: isolation",
        "The ground moves 5 mm at 1.6 Hz instead of a force pushing <m>m<sub>4</sub></m>. The Frequency response tab shows the "
        "transmissibility: 1 at low frequency, peaks at the modes, and below 1 well above them. At 1.6 Hz "
        "<m>m<sub>3</sub></m> already moves less than the ground.",
        base=(5.0, 1.6),
        apply=True,
        window=4.0,
        frf_tab=True,
    ),
    SimTrial(
        "Vibration absorber (undamped)",
        "A small mass tuned to the machine's frequency, driven there. After the start-up transient <m>m<sub>1</sub></m> stands "
        "still and only the absorber moves: in Element forces its spring carries the applied force. Change "
        "the drive frequency a little and <m>m<sub>1</sub></m> starts moving again.",
        preset="Vibration absorber",
        coords="Element forces",
        apply=True,
        predict=Prediction(
            "A small undamped absorber tuned to the drive's frequency, on a machine driven there. Once the start-up "
            "has died away, what does the machine (m1) do?",
            (
                "It swings half as much as without the absorber",
                "It swings at resonance",
                "It stands still",
            ),
            2,
            why=(
                'Undamped and tuned exactly, the absorber cancels the force on the machine wholly, not by half.',
                "The absorber splits the machine's resonance into two, either side of the tuning; at the tuning itself the machine sits at an antiresonance.",
                '',
            ),
        ),
    ),
    SimTrial(
        "Tuned mass damper (Den Hartog)",
        "The Frequency response tab: the dashed primary alone peaks at 40 times its static deflection, the "
        "damped system at under 6. Set <m>c<sub>2</sub></m> to 0: two sharp peaks. Set it to 5: the damper locks the "
        "absorber to <m>m<sub>1</sub></m> and one tall peak comes back. Every curve passes close to the same two fixed points.",
        preset="Tuned mass damper",
        frf_tab=True,
        apply=True,
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _two_masses(rng: np.random.Generator) -> tuple[float, float, float, float]:
    return (
        pick(rng, (1, 2, 4)),
        pick(rng, (0.5, 1, 2)),
        pick(rng, (200, 400, 800)),
        pick(rng, (100, 200, 400)),
    )


def _two_mass_setup(m1: float, m2: float, k1: float, k2: float) -> dict:
    return dict(masses=(m1, m2), springs=(k1, k2), dampers=(0.2, 0.2), release=0)


def _lowest_frequency(rng: np.random.Generator) -> Question:
    m1, m2, k1, k2 = _two_masses(rng)
    w = modal_analysis(ChainSystem(np.array([m1, m2]), np.array([k1, k2]), np.zeros(2))).modes[0].omega_n
    return Question(
        f"A chain of two masses: m<sub>1</sub> = {sig(m1, 6)} kg on k<sub>1</sub> = {sig(k1, 6)} N/m to the ground, and "
        f"m<sub>2</sub> = {sig(m2, 6)} kg on k<sub>2</sub> = {sig(k2, 6)} N/m to m<sub>1</sub>. What is its lowest natural "
        "frequency?",
        w / TWO_PI,
        f"K = [[k<sub>1</sub> + k<sub>2</sub>, −k<sub>2</sub>], [−k<sub>2</sub>, k<sub>2</sub>]], M = "
        f"diag(m<sub>1</sub>, m<sub>2</sub>); det(K − ω²M) = 0 is a quadratic in ω²: m<sub>1</sub>m<sub>2</sub>ω⁴ "
        f"− ((k<sub>1</sub> + k<sub>2</sub>)m<sub>2</sub> + k<sub>2</sub>m<sub>1</sub>)ω² + k<sub>1</sub>k<sub>2</sub> "
        f"= 0. Its smaller root is ω² = {number(w * w)}, so f<sub>1</sub> = {number(w)}/2π = {number(w / TWO_PI)} Hz.",
        unit="Hz",
        setup=_two_mass_setup(m1, m2, k1, k2),
    )


def _shape_ratio(rng: np.random.Generator) -> Question:
    m1, m2, k1, k2 = _two_masses(rng)
    w2 = modal_analysis(ChainSystem(np.array([m1, m2]), np.array([k1, k2]), np.zeros(2))).modes[0].omega_n ** 2
    w2 = rounded(w2)
    ratio = (k1 + k2 - w2 * m1) / k2
    return Question(
        f"The same kind of chain: m<sub>1</sub> = {sig(m1, 6)} kg on k<sub>1</sub> = {sig(k1, 6)} N/m, m<sub>2</sub> = "
        f"{sig(m2, 6)} kg on k<sub>2</sub> = {sig(k2, 6)} N/m. Its first mode has ω² = {number(w2)} (rad/s)². In that mode, "
        "how far does m<sub>2</sub> move for each unit m<sub>1</sub> moves?",
        ratio,
        f"The first row of (K − ω²M)φ = 0: (k<sub>1</sub> + k<sub>2</sub> − ω²m<sub>1</sub>)φ<sub>1</sub> = "
        f"k<sub>2</sub>φ<sub>2</sub>, so φ<sub>2</sub>/φ<sub>1</sub> = ({sig(k1 + k2, 6)} − {number(w2)} × {sig(m1, 6)})/{sig(k2, 6)} = "
        f"{number(ratio)}: positive, the masses move together.",
        setup=_two_mass_setup(m1, m2, k1, k2),
    )


def _rayleigh(rng: np.random.Generator) -> Question:
    m = pick(rng, (1, 2, 5))
    k = pick(rng, (200, 400, 1000))
    guess = pick(rng, (1.5, 2.0, 3.0))
    x = np.array([1.0, guess])
    system = ChainSystem(np.full(2, m), np.full(2, k), np.zeros(2))
    _, _, K = system.matrices()
    w2 = float(x @ K @ x) / (m * float(x @ x))
    exact = modal_analysis(system).modes[0].fn_hz
    return Question(
        f"Two {sig(m, 6)} kg masses on two {sig(k, 6)} N/m springs (ground, m<sub>1</sub>, m<sub>2</sub>). Guess the first "
        f"mode's shape as x = (1, {sig(guess, 6)}). What frequency does Rayleigh's quotient give?",
        math.sqrt(w2) / TWO_PI,
        f"ω² ≈ xᵀKx / xᵀMx: the springs stretch by 1 and {number(guess - 1)}, so xᵀKx = {sig(k, 6)}(1 + "
        f"{number((guess - 1) ** 2)}) = {number(float(x @ K @ x))}; xᵀMx = {sig(m, 6)}(1 + {number(guess**2)}) = "
        f"{number(m * float(x @ x))}. ω² = {number(w2)}, f = {number(math.sqrt(w2) / TWO_PI)} Hz, above the exact "
        f"{number(exact)} Hz, as it always is.",
        unit="Hz",
        setup=dict(masses=(m, m), springs=(k, k), dampers=(0.2, 0.2), release=0),
    )


def _dunkerley(rng: np.random.Generator) -> Question:
    m1, m2, k1, k2 = _two_masses(rng)
    s = m1 / k1 + m2 * (1 / k1 + 1 / k2)
    exact = modal_analysis(ChainSystem(np.array([m1, m2]), np.array([k1, k2]), np.zeros(2))).modes[0].fn_hz
    return Question(
        f"Two masses: m<sub>1</sub> = {sig(m1, 6)} kg on k<sub>1</sub> = {sig(k1, 6)} N/m to the ground, m<sub>2</sub> = "
        f"{sig(m2, 6)} kg on k<sub>2</sub> = {sig(k2, 6)} N/m to m<sub>1</sub>. What lower bound on f<sub>1</sub> does "
        "Dunkerley's sum give?",
        1 / math.sqrt(s) / TWO_PI,
        f"The flexibilities at each mass: (K<sup>−1</sup>)<sub>11</sub> = 1/k<sub>1</sub>, (K<sup>−1</sup>)<sub>22</sub> = "
        f"1/k<sub>1</sub> + 1/k<sub>2</sub>. 1/ω² ≈ m<sub>1</sub>(K<sup>−1</sup>)<sub>11</sub> + "
        f"m<sub>2</sub>(K<sup>−1</sup>)<sub>22</sub> = {number(s)} s², so ω = {number(1 / math.sqrt(s))} rad/s, "
        f"f = {number(1 / math.sqrt(s) / TWO_PI)} Hz, below the exact {number(exact)} Hz.",
        unit="Hz",
        setup=_two_mass_setup(m1, m2, k1, k2),
    )


def _proportional_zeta(rng: np.random.Generator) -> Question:
    beta = pick(rng, (0.002, 0.005, 0.01))
    r = int(pick(rng, (2, 3, 4)))
    w = modal_analysis(ChainSystem.uniform(4)).modes[r - 1].omega_n
    w = rounded(w)
    return Question(
        f"The default chain (four 1 kg masses on 400 N/m springs) has every damper β = {sig(beta, 6)} s times its "
        f"spring. Mode {r} is at ω = {number(w)} rad/s. What is its damping ratio?",
        beta * w / 2.0,
        f"C = βK keeps the modes real, and each mode's ζ = φᵀCφ/2ω = βω²/2ω = βω/2 = {sig(beta, 6)} × {number(w)}/2 = "
        f"{number(beta * w / 2)}: the higher modes are damped more.",
        setup=dict(damping=tuple((i, 400.0 * beta) for i in range(4)), coords="Modal", release=r - 1),
    )


def _absorber_stiffness(rng: np.random.Generator) -> Question:
    m = pick(rng, (1, 2, 5))
    k = pick(rng, (400, 1000, 2000))
    ma = rounded(pick(rng, (0.05, 0.1, 0.2)) * m)
    f = rounded(math.sqrt(k / m) / TWO_PI)
    ka = ma * (TWO_PI * f) ** 2
    return Question(
        f"A {sig(m, 6)} kg machine on {sig(k, 6)} N/m is shaken at {number(f)} Hz. A {number(ma)} kg absorber is to be hung "
        "on it to hold it still at that frequency. What spring should the absorber have?",
        ka,
        f"Tuned to the drive, the absorber's spring pushes back with the whole force and the machine stands "
        f"still: k<sub>a</sub> = m<sub>a</sub>(2πf)² = {number(ma)} × {number(TWO_PI * f)}² = {number(ka)} N/m.",
        unit="N/m",
        setup=dict(
            masses=(m, ma),
            springs=(k, rounded(ka, 4)),
            dampers=(0.2, 0.0),
            target=0,
            freq_hz=f,
            apply=True,
            frf_tab=True,
        ),
    )


def _proportional_release(rng: np.random.Generator) -> Question:
    r = int(pick(rng, (2, 3)))
    return Question(
        f"The default chain, its dampers proportional to its springs (C = βK), is released in mode {r}'s shape. "
        f"What do the other modes do as it decays?",
        0,
        "Nothing: proportional damping doesn't couple the modes, so each modal coordinate obeys its own "
        f"equation and only mode {r}'s has started moving. It decays in one clean shape.",
        choices=("They stay still", f"They pick up energy from mode {r}", "They all decay together"),
        why=(
            "",
            "That takes damping that couples the modes. C = βK is diagonal in the modal coordinates, so no energy "
            "passes between them.",
            "Only one mode was started: the others have nothing to decay from.",
        ),
        setup=dict(coords="Modal", by_mode=True, speed=0.25, window=2.05, release=r - 1),
        predict=True,
    )


def _one_strong_damper(rng: np.random.Generator) -> Question:
    return Question(
        "The default chain with only its first damper made strong (c<sub>1</sub> = 15 N·s/m, the others 2) is "
        "released in mode 3's shape. What do modes 1 and 2 do?",
        0,
        "They pick up energy: the damping is no longer proportional, φᵀCφ has terms off the diagonal, and they "
        "couple the modes. Mode 1, the least damped, ends up with most of what is left.",
        choices=("They pick up energy from mode 3", "They stay still", "They lose energy to mode 3"),
        why=(
            "",
            "That holds for proportional damping. One strong damper makes φᵀCφ non-diagonal, and its terms off the "
            "diagonal pass energy between the modes.",
            "They start with none to lose: only mode 3 was released.",
        ),
        setup=dict(damping=((0, 15.0),), coords="Modal", by_mode=True, speed=0.25, window=2.05, release=2),
        predict=True,
    )


def _absorber_at_tuning(rng: np.random.Generator) -> Question:
    return Question(
        "A machine with an undamped absorber tuned to the drive's frequency is driven at that frequency. What "
        "does the machine do once the start-up has died away?",
        0,
        "It stands still: the absorber swings so that its spring pushes on the machine with exactly the "
        "opposite of the applied force. (The absorber adds two new resonances either side, though.)",
        choices=("It stands still", "It swings at resonance", "It swings half as much as without the absorber"),
        why=(
            "",
            "The absorber splits the machine's resonance into two, either side of the tuning; at the tuning itself "
            "the machine sits at an antiresonance.",
            "Undamped and tuned exactly, the absorber cancels the force on the machine wholly, not by half.",
        ),
        setup=dict(preset="Vibration absorber", apply=True, frf_tab=True),
        predict=True,
    )


def _absorber_spec(rng: np.random.Generator) -> Question:
    m = pick(rng, (1, 2, 5))
    k = pick(rng, (400, 1000, 2000))
    c = rounded(0.04 * math.sqrt(k * m))
    force = pick(rng, (1, 2, 5))
    f = rounded(math.sqrt(k / m) / TWO_PI)
    w2 = (TWO_PI * f) ** 2
    cap = rounded(0.2 * m)
    ma = rounded(0.8 * cap)
    ka = rounded(ma * w2, 5)
    stroke = rounded(1.2e3 * force / ka, 2)  # mm: the absorber's swing ≈ F/k_a
    alone = 1e3 * force * abs(frf(ChainSystem(np.array([m]), np.array([k]), np.array([c])), np.array([f]), 0)[0, 0])
    still = rounded(0.01 * alone, 2)  # mm: a hundredth of its swing without the absorber

    def goal(t: SimTrial):
        system = chain(t)
        driven = t.kind in (None, ForceKind.HARMONIC) and t.base is None
        drive = Requirement(
            f"The drive: {sig(force, 6)} N at {number(f)} Hz on m<sub>1</sub>",
            f"{number(t.force or 0)} N at {number(t.freq_hz or 0)} Hz on m{(t.target or 0) + 1}",
            driven
            and t.target == 0
            and abs((t.force or 0) - force) <= 0.005 * force
            and abs((t.freq_hz or 0) - f) <= 0.0005 * f,
        )
        x = 1e3 * force * np.abs(frf(system, np.array([f]), 0)[0]) if system.n == 2 else np.full(2, np.inf)
        return (
            kept("The machine's mass m<sub>1</sub>", float(system.masses[0]), m, "kg"),
            kept("Its mount k<sub>1</sub>", float(system.stiffness[0]), k, "N/m"),
            kept("Its damper c<sub>1</sub>", float(system.damping[0]), c, "N·s/m"),
            drive,
            Requirement("One absorber (two masses)", f"{system.n} mass{'es' if system.n > 1 else ''}", system.n == 2),
            at_most("The absorber's mass", float(system.masses[1]) if system.n > 1 else 0.0, cap, "kg"),
            at_most("The machine's swing", float(x[0]), still, "mm"),
            at_most("The absorber's swing", float(x[1]), stroke, "mm"),
        )

    return Question(
        f"A {sig(m, 6)} kg machine on a {sig(k, 6)} N/m mount with a {number(c)} N·s/m damper is shaken by {sig(force, 6)} N at "
        f"{number(f)} Hz, its resonance. Hang an absorber on it (a second mass on its own spring) so the machine "
        f"swings no more than ±{number(still, 2)} mm. The absorber may weigh {number(cap)} kg at most, and has "
        f"room to swing ±{number(stroke, 2)} mm.",
        0,
        f"Tuned to the drive, k<sub>a</sub> = m<sub>a</sub>ω² with ω² = {number(w2)}, the absorber's spring "
        f"cancels the force: the machine stands still and the absorber swings F/k<sub>a</sub>. Room for "
        f"±{number(stroke, 2)} mm needs k<sub>a</sub> ≥ {number(1e3 * force / stroke)} N/m, so m<sub>a</sub> ≥ "
        f"{number(1e3 * force / stroke / w2)} kg. Take {number(ma)} kg on {number(ka, 5)} N/m, with no damper "
        f"(one would let the machine move). Without it the machine swings ±{number(alone)} mm.",
        setup=dict(masses=(m,), springs=(k,), dampers=(c,), target=0, freq_hz=f, force=force, frf_tab=True),
        goal=goal,
        design=dict(masses=(m, ma), springs=(k, ka), dampers=(c, 0.0), target=0, freq_hz=f, force=force, frf_tab=True),
    )


def _stiffer_damper(rng: np.random.Generator) -> Question:
    return Question(
        "A single damper at the base of the chain is made stiffer and stiffer. What does mode 1's exact damping "
        "ratio do?",
        0,
        "It rises to a peak and falls again: a stiff damper holds its ends together and stops working, and the "
        "chain's modes become those with that joint locked. The approximation's ζ keeps rising.",
        choices=("It rises, then falls", "It keeps rising", "It rises, then levels off"),
        why=(
            "",
            "That's the modal-damping approximation, which keeps the undamped shape. A very stiff damper locks its "
            "ends together and stops working, so the exact ζ falls again.",
            "A damper too stiff to stretch takes no energy: the exact ζ falls back toward zero as it locks its joint.",
        ),
        setup=dict(dampers=(20.0, 0.0, 0.0, 0.0), damping_tab=True, curves=True),
        predict=True,
    )


def _best_damper_spec(rng: np.random.Generator) -> Question:
    least = pick(rng, (0.12, 0.13, 0.14))

    def goal(t: SimTrial) -> tuple[Requirement, ...]:
        system = chain(t)
        n = system.n
        same = (
            n == 4
            and bool(np.allclose(system.masses, 1.0, rtol=0.005))
            and bool(np.allclose(system.stiffness, 400.0, rtol=0.005))
        )
        others = float(np.sum(system.damping[1:])) if n > 1 else 0.0
        d = modal_analysis(system).modes[0].damped
        zeta = -d.eigenvalue.real / abs(d.eigenvalue) if d is not None else 0.0
        return (
            Requirement("The default chain's masses and springs", f"{n} masses", same),
            Requirement(
                "Only a damper at the base (c<sub>2</sub> … c<sub>4</sub> = 0)",
                f"{number(others)} N·s/m besides",
                others == 0,
            ),
            at_least("Mode 1's exact ζ", zeta, least),
        )

    return Question(
        f"The default chain with only one damper, at its base. Choose c<sub>1</sub> so mode 1's exact damping ratio "
        f"is at least {sig(least, 6)}.",
        0,
        "Mode 1's ζ rises with c<sub>1</sub> to a peak of 0.147 at about 60 N·s/m, then falls as the damper locks "
        "m1 to the wall (the Damping tab draws it); a stiffer damper is worse, not better. Anything near 60 N·s/m "
        "does.",
        setup=dict(dampers=(5.0, 0.0, 0.0, 0.0), damping_tab=True),
        goal=goal,
        design=dict(dampers=(60.0, 0.0, 0.0, 0.0), damping_tab=True),
    )


def _approx_zeta(rng: np.random.Generator) -> Question:
    c = pick(rng, (5, 10, 20))
    r = int(pick(rng, (1, 2, 3, 4)))
    e = int(pick(rng, (1, 2, 3, 4)))  # the damper's element
    system = ChainSystem(np.ones(4), np.full(4, 400.0), np.zeros(4))
    mode = modal_analysis(system).modes[r - 1]
    phi = np.round(mode.shape_mass_normalized, 3)
    w = rounded(mode.omega_n)
    lower = phi[e - 2] if e > 1 else 0.0
    stretch = phi[e - 1] - lower
    if abs(stretch) <= 0.05:
        return _approx_zeta(rng)
    zeta = c * stretch**2 / (2 * w)
    ends = (
        f"φ<sub>{e - 1}</sub> = {sig(lower, 6)} and φ<sub>{e}</sub> = {sig(phi[e - 1], 6)}"
        if e > 1
        else f"φ<sub>1</sub> = {sig(phi[0], 6)} (the ground still)"
    )
    return Question(
        f"The default chain with a single damper, c = {sig(c, 6)} N·s/m on element {e}. Its undamped mode {r} "
        f"(mass-normalized) has {ends}, at ω = {number(w)} rad/s. What ζ does the proportional approximation give it?",
        zeta,
        f"ζ ≈ φᵀCφ/2ω, and a single damper's φᵀCφ is c times its stretch squared: {sig(c, 6)} × ({number(stretch)})² / "
        f"(2 × {number(w)}) = {number(zeta)}. Whether the exact mode agrees depends on how much the damper "
        "changes the shape.",
        tolerance=0.03,
        setup=dict(dampers=tuple(float(c) if i == e - 1 else 0.0 for i in range(4))),
    )


def _drift_time(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (2, 3, 4)))
    m = pick(rng, (0.5, 1, 2))
    c1 = pick(rng, (1, 2, 5, 10))
    tau = n * m / c1
    return Question(
        f"A chain of {n} masses of {sig(m, 6)} kg has no spring to the ground, only a damper of {sig(c1, 6)} N·s/m "
        "there. Pushed, it slides to a new position as its velocity dies away. With what time constant?",
        tau,
        f"Moving together, the chain is its whole mass on the ground damper: m<sub>total</sub>v' = −c<sub>1</sub>v, a "
        f"real root λ = −c<sub>1</sub>/Σm, τ = Σm/c<sub>1</sub> = {number(n * m)}/{sig(c1, 6)} = {number(tau)} s.",
        unit="s",
    )


def _made_proportional(rng: np.random.Generator) -> Question:
    return Question(
        "A chain with a single damper has complex modes. Its dampers are replaced by ones proportional to its springs "
        "(c<sub>i</sub> = βk<sub>i</sub>). What becomes of its exact modes' shapes?",
        0,
        "They become real, the undamped shapes: with C = βK, ΦᵀCΦ is diagonal, the modes don't couple, and every "
        "mass moves in phase or in antiphase.",
        choices=("They become the real undamped shapes", "They stay as complex as they were", "They grow more complex"),
        why=(
            "",
            "The single damper made them complex. With C = βK, ΦᵀCΦ is diagonal and the modes are the real "
            "undamped ones.",
            "Proportional damping couples no modes: the shapes come out real, every mass in phase or in antiphase.",
        ),
        setup=dict(dampers=(20.0, 0.0, 0.0, 0.0)),
        predict=True,
    )


def _damper_at_top(rng: np.random.Generator) -> Question:
    return Question(
        "A single 20 N·s/m damper between m3 and m4 of the default chain. How does the proportional approximation's ζ "
        "of mode 4 compare with the exact one?",
        0,
        "About ten times too high (0.17 against 0.017): the approximation counts the damper's stretch in the "
        "undamped mode 4, but in the exact mode m3 and m4 move nearly together, so the damper hardly works.",
        choices=("Far too high", "About right", "Far too low"),
        why=(
            "",
            "The approximation counts the damper's stretch in the undamped mode 4, but in the exact mode m3 and m4 "
            "move nearly together, so the damper hardly works.",
            "The approximation keeps the undamped shape, which stretches the damper hard. The exact mode avoids "
            "stretching it, so it's the exact ζ that's lower.",
        ),
        setup=dict(dampers=(0.0, 0.0, 0.0, 20.0), damping_tab=True),
        predict=True,
    )


PROBLEMS = tuple(
    Problem(key, title, "sim_page", f"See {page_link('sim_page', anchor, section)}{more}.", make)
    for key, title, anchor, section, more, make in (
        (
            "lowest-frequency",
            "Two masses: the lowest mode",
            "undamped-normal-modes-real",
            "Undamped normal modes",
            ": det(K − ω²M) = 0",
            _lowest_frequency,
        ),
        (
            "shape-ratio",
            "Two masses: the mode's shape",
            "undamped-normal-modes-real",
            "Undamped normal modes",
            "",
            _shape_ratio,
        ),
        ("rayleigh", "Rayleigh's quotient", "rayleigh-quotient", "Estimating a frequency", "", _rayleigh),
        ("dunkerley", "Dunkerley's sum", "dunkerley", "A lower bound: Dunkerley's sum", "", _dunkerley),
        (
            "proportional-zeta",
            "Proportional damping's ζ",
            "proportional-damping",
            "Proportional damping",
            "",
            _proportional_zeta,
        ),
        (
            "absorber-stiffness",
            "Tune an absorber",
            "vibration-absorbers-and-tuned-mass-dampers",
            "Vibration absorbers",
            "",
            _absorber_stiffness,
        ),
        (
            "proportional-release",
            "Predict: a mode released",
            "watching-the-modal-coordinates",
            "Watching the modal coordinates",
            "",
            _proportional_release,
        ),
        (
            "one-strong-damper",
            "Predict: one strong damper",
            "non-proportional-damping-and-coupling",
            "Non-proportional damping",
            "",
            _one_strong_damper,
        ),
        ("stiffer-damper", "Predict: a stiffer damper", "damper-sweep", "One damper", "", _stiffer_damper),
        (
            "best-damper-spec",
            "Spec: the best damper",
            "damper-sweep",
            "One damper",
            ": is the stiffest best?",
            _best_damper_spec,
        ),
        (
            "absorber-at-tuning",
            "Predict: an absorber at its tuning",
            "vibration-absorbers-and-tuned-mass-dampers",
            "Vibration absorbers",
            "",
            _absorber_at_tuning,
        ),
        (
            "absorber-spec",
            "Spec: hold a machine still",
            "vibration-absorbers-and-tuned-mass-dampers",
            "Vibration absorbers",
            ": what sets the absorber's spring, and what its swing?",
            _absorber_spec,
        ),
        (
            "approx-zeta",
            "The approximation's ζ",
            "non-proportional-damping-and-coupling",
            "Non-proportional damping",
            "",
            _approx_zeta,
        ),
        (
            "made-proportional",
            "Predict: make it proportional",
            "exact-damped-modes-are-complex",
            "Exact damped modes are complex",
            "",
            _made_proportional,
        ),
        (
            "drift-time",
            "A chain that slides",
            "exact-damped-modes-are-complex",
            "Exact damped modes are complex",
            ": a real root",
            _drift_time,
        ),
        ("damper-at-top", "Predict: a damper at the top", "damper-sweep", "One damper", "", _damper_at_top),
    )
)


COUPLING_TIP = (
    "<p><b>Coupling index</b> = the largest off-diagonal term of the modal damping "
    "matrix C<sub>m</sub> = Φ<sup>T</sup>CΦ, relative to its diagonal:</p>"
    "<p>&nbsp;&nbsp;max<sub>r≠s</sub> |C<sub>m,rs</sub>| / √(C<sub>m,rr</sub> C<sub>m,ss</sub>)</p>"
    "<p>0 means the damping does not couple the undamped modes (proportional damping). "
    "It can never exceed 1, because C<sub>m</sub> is positive semidefinite. "
    "Values near 1 mean the damping force from one mode's motion drives another mode "
    "about as strongly as it damps its own. How much this matters also depends on how "
    "close the modes' frequencies are. See the Theory tab.</p>"
)

# The page's tips, here rather than in its Qt modules so the port reads them (`native_data`, `TIPS`).
METHOD_TIP = (
    "<p><b>Classical:</b> solve the undamped problem Kφ = ω²Mφ for N real mode shapes, "
    "then estimate each mode's damping from φᵀCφ. Exact only for proportional damping.</p>"
    "<p><b>State-space:</b> rewrite the N second-order equations as 2N first-order ones, "
    "ż = Az with z = [x, ẋ], and solve the full damped eigenproblem Aψ = λψ. This gives "
    "2N eigenvalues: complex-conjugate pairs λ, λ* for oscillatory modes (and real ones for "
    "overdamped motion), with complex mode shapes. Exact for any damping.</p>"
)

RELEASE_TIP_COMMON = (
    "<p><b>Free vibration from a mode shape.</b></p>"
    "<p>Switches off the applied force, puts the masses into the mode selected in the table "
    "above (the first row if none is selected), then lets go.</p>"
)

RELEASE_TIP = {
    Method.CLASSICAL: RELEASE_TIP_COMMON + "<p>The masses start at rest in the real (undamped) shape.</p>"
    "<p>With <b>proportional</b> damping only that mode responds: every mass oscillates "
    "at the mode's damped frequency f<sub>d</sub>, keeping the same shape while the motion "
    "decays at the rate set by ζ.</p>"
    "<p>With <b>non-proportional</b> damping the real shape is not an exact "
    "mode, so other modes are excited too and the shape drifts as it decays.</p>",
    Method.STATE_SPACE: RELEASE_TIP_COMMON
    + "<p>The motion of one eigenvalue pair is x(t) = Re(ψ e<sup>λt</sup>), so the masses "
    "start at displacement Re(ψ) <i>with velocity</i> Re(λψ). That excites only this "
    "eigenvalue pair, even with non-proportional damping: the masses keep their relative "
    "amplitudes and phase lags while the motion decays.</p>"
    "<p>λ and its conjugate λ* give the same real motion, so releasing either one does "
    "the same thing. A real eigenvalue releases a non-oscillatory decay.</p>",
}

COORDS_TIP_COMMON = (
    "<p><b>Physical coordinates:</b> the displacement x<sub>i</sub> of each mass.</p>"
    "<p><b>Modal coordinates:</b> the same motion split into one curve per mode, "
    "in mode colors. Each curve is that mode's share of the displacement of the mass it "
    "moves most (where its shape is 1), so its size compares directly with x. "
    "The past motion is projected onto the modes of the current parameters. While the "
    "ground moves, the modes split the motion relative to it, x − x<sub>g</sub>.</p>"
)

COORDS_TIP = {
    Method.CLASSICAL: COORDS_TIP_COMMON + "<p><b>Classical:</b> q = Φ<sup>T</sup>Mx with the real mode shapes, and "
    "x = Σ φ<sub>r</sub> q<sub>r</sub> exactly. With <b>proportional</b> damping each "
    "q<sub>r</sub> is an independent damped oscillator: release a mode and only its curve "
    "moves. With <b>non-proportional</b> damping the damping couples them, so the other "
    "curves pick up motion too.</p>",
    Method.STATE_SPACE: COORDS_TIP_COMMON + "<p><b>State-space:</b> p = V<sup>−1</sup>z with the complex eigenvectors "
    "V = [ψ; λψ], using velocities as well as displacements. A conjugate pair adds "
    "2 Re(ψp) to x, so its curve is 2 Re(p); a real root's curve is p. These decouple "
    "for <i>any</i> damping: release a complex mode and only its curve moves.</p>",
}

ENERGY_COORDS_TIP = (
    "<p><b>Energy:</b> the energy bars beside the animation as time histories. "
    "Kinetic energy T, potential energy V and the stored energy T + V; the energy given "
    "by a release or a parameter edit E<sub>0</sub>, the work done by the force (or the moving "
    "ground) W and "
    "the energy dissipated by the dampers D and by friction D<sub>f</sub>, all since the last "
    "reset. At every instant</p>"
    "<p>&nbsp;&nbsp;E<sub>0</sub> + W = T + V + D + D<sub>f</sub>.</p>"
    "<p>Release a mode: T and V swap twice per cycle while T + V decays and D rises to "
    "E<sub>0</sub>. Drive at resonance: W and D climb together once T + V has built up.</p>"
)

FORCES_COORDS_TIP = (
    "<p><b>Element forces:</b> the tension in each spring and damper, in the colors of "
    "their rows under <i>System parameters</i>. Element i joins mass i−1 to mass i "
    "(element 1 joins mass 1 to the ground).</p>"
    "<p>&nbsp;&nbsp;spring: k<sub>i</sub>(x<sub>i</sub> − x<sub>i−1</sub>), "
    "damper: c<sub>i</sub>(ẋ<sub>i</sub> − ẋ<sub>i−1</sub>)</p>"
    "<p>Positive is tension: the element is stretched (or stretching) and pulls its two "
    "masses together. <i>Spring + damper</i> is the total force the element carries; "
    "for element 1 that is the force on the ground. With ground motion, element 1 stretches "
    "by x<sub>1</sub> − x<sub>g</sub>.</p>"
    "<p>Apply a step force at the last mass: once the motion settles, every spring carries "
    "the full force and the dampers carry none. While it vibrates, each element also carries "
    "the inertia force of the masses beyond it. The damper force leads the spring force "
    "by a quarter cycle.</p>"
)

COMPARE_TIP = (
    "<p>Also draws, thin and dashed, the frequency response of the chain with its last mass "
    "removed. When the last mass is a vibration absorber or tuned mass damper (see "
    "<i>System parameters → Preset</i>), this is the structure before it was added.</p>"
    "<p>An undamped absorber puts an antiresonance at its own frequency √(k/m), where the "
    "mass it hangs on stands still, and splits the old resonance into two peaks. A tuned "
    "mass damper's damper flattens those two peaks.</p>"
)

FRICTION_FRF_TIP = (
    "<p>Friction is nonlinear, so the chain has no single frequency response: its force stays "
    "the same as the motion grows, so it matters most for small motions.</p>"
    "<p>The dash-dot curves keep only the first harmonic of each friction force, a square wave "
    "against the velocity of size F<sub>f</sub>: its fundamental is a damper "
    "c<sub>eq</sub> = 4F<sub>f</sub>/πωX that weakens as the amplitude X grows. The chain is "
    "solved at each frequency with these dampers, at the amplitude set on the Excitation panel "
    "(a force, or a ground motion). A mass that friction holds still through the whole cycle "
    "leaves a gap.</p>"
    "<p>Raise the amplitude and the curves approach the linear ones; lower it and friction "
    "flattens the peaks. It's an approximation: good while every mass slides through the cycle, "
    "rougher near sticking, where the real motion stick-slips. Compare a harmonic drive on the "
    "simulation, or the stepped sine on the Virtual modal test.</p>"
)

RELEASE_FIT_TIP = (
    "<p>While <i>Auto-scale animation and plots</i> is on, the plot window is also "
    "fitted to this mode (Simulation \u2192 Fit window cycles).</p>"
)

PRESET_TIP = (
    "<p>Load a ready-made chain, and the excitation that shows it off. The simulation is "
    "reset.</p>"
    "<p>The absorber presets put one small mass on the end of the chain, tuned to a mode of "
    "the chain it is attached to. The <i>Frequency response</i> tab then also shows the "
    "chain without it (dashed). Edit the absorber's k and c to see what mistuning does.</p>"
)

FRICTION_TIP = (
    "<p><b>Coulomb friction</b> between mass i and the floor: a force of size "
    "F<sub>f</sub> = μN (N) against the mass's velocity while it slides. At rest it holds "
    "the mass still as long as the pull of the springs, dampers and force on it is no more "
    "than the static friction F<sub>s</sub> (F<sub>f</sub> unless <i>Static / sliding</i> is "
    "raised). 0 means no friction.</p>"
    "<p>Friction makes the chain <b>nonlinear</b>: the force does not grow with the motion, "
    "so doubling the input does not double the response. Released from rest, a single mass "
    "still swings at its undamped natural frequency, but loses a fixed 4F<sub>f</sub>/k of "
    "amplitude per cycle (a straight-line decay rather than viscous damping's exponential) "
    "and stops for good at the first turn within F<sub>s</sub>/k of its rest position, "
    "F<sub>s</sub> being the static friction (see <i>Static / sliding</i> below).</p>"
    "<p>Only the simulation includes friction. The modes, frequency responses and the other "
    "pages use M, C and K, the linear part of the chain. Two approximations bring it back: the "
    "modal table's <i>ζ friction</i> column, friction's equivalent viscous damping at a chosen "
    "amplitude, and the dash-dot curves on the Frequency response tab, the response at the "
    "Excitation panel's amplitude.</p>"
)

STATIC_TIP = (
    "<p><b>Static friction</b> as a multiple of the sliding friction F<sub>f</sub>, the same for "
    "every mass (the same floor under each). A mass at rest stays stuck until the pull of its "
    "springs, dampers and the force exceeds F<sub>s</sub> = ratio × F<sub>f</sub>; then it slides "
    "against the smaller F<sub>f</sub>, so it lurches off.</p>"
    "<p>Above 1 this gives <b>stick-slip</b>: pull a mass slowly through a spring (a slow ground "
    "motion, or a slow force) and it sticks while the spring winds up, jumps, and sticks again, "
    "like a squeaking door or a bowed violin string. Static friction holds; it does no work, so "
    "the energy balance is unchanged.</p>"
)

BASE_TIP = (
    "<p><b>Ground motion (base excitation):</b> instead of pushing a mass, the wall that "
    "k<sub>1</sub> and c<sub>1</sub> are fixed to moves, x<sub>g</sub>(t), like a machine on a "
    "shaking floor or a building in an earthquake. It reaches the chain only through element 1, "
    "as the force k<sub>1</sub>x<sub>g</sub> + c<sub>1</sub>ẋ<sub>g</sub> on m1.</p>"
    "<p>The plots show the absolute displacements x; the <i>Frequency response</i> tab shows "
    "the transmissibility |X<sub>i</sub>/X<sub>g</sub>|, which is 1 at low frequency (the chain "
    "moves with the ground) and falls away above the modes (isolation). For a single mass "
    "it is below 1 only above √2 f<sub>n</sub>, whatever the damping.</p>"
)

CHIRP_TIP = (
    "<p><b>Chirp:</b> a sine whose frequency sweeps from the start to the end frequency over "
    "the sweep time, then stops. As it passes each natural frequency the response swells, so "
    "a slow sweep traces out the frequency response in time. The dashed line on the "
    "<i>Frequency response</i> tab follows the frequency.</p>"
    "<p>Sweep too fast and a lightly damped mode has no time to build up: its peak comes "
    "late and low, and it rings on after the sweep has moved on.</p>"
    "<p><b>Log sweep:</b> equal time per octave rather than per hertz. A mode's bandwidth "
    "(2ζf<sub>n</sub>) and its cycles per second both grow with frequency, so a linear sweep "
    "rushes through the low modes; a log sweep gives each mode (at equal damping) about the "
    "same time across its peak.</p>"
)

BY_TYPE_TIP = (
    "<p><b>Stored now:</b> kinetic energy T = ½ẋ<sup>T</sup>Mẋ and potential energy "
    "V = ½x<sup>T</sup>Kx (the springs). As a mode vibrates, energy swings between T and "
    "V twice per cycle while their sum only decays.</p>"
    "<p><b>Since reset:</b> where the energy came from and where it went. <i>In</i>: "
    "energy given by releasing a mode or editing a parameter (a stiffer spring holds more "
    "energy at the same stretch), and the work done by the force, ∫F·ẋ dt, or by the moving "
    "ground, −∫N<sub>1</sub>ẋ<sub>g</sub> dt (N<sub>1</sub>: tension in element 1). <i>Out</i>: "
    "the energy stored now, and the energy the dampers turned into heat, "
    "∫ẋ<sup>T</sup>Cẋ dt, and friction, Σ F<sub>f,i</sub> × (distance mass i slid). All are "
    "integrated exactly, so the two columns always match. "
    "A force that pushes against the motion takes energy out; it then shows in the "
    "<i>Out</i> column.</p>"
    "<p>The stored-energy bars are scaled to the largest stored energy in the plot window "
    "(frozen while <i>Auto-scale</i> is off); the balance columns to their total.</p>"
)

BY_MODE_TIP = (
    "<p>Each bar is one undamped (classical) mode's share of the stored energy T + V now, "
    "so it shows where the energy is even while the total decays. With "
    "mass-normalized modal coordinates q = Φ<sup>T</sup>Mx,</p>"
    "<p>&nbsp;&nbsp;T + V = Σ ½(q̇<sub>r</sub>² + ω<sub>r</sub>²q<sub>r</sub>²)</p>"
    "<p>exactly, for any damping, because Φ<sup>T</sup>MΦ = I and "
    "Φ<sup>T</sup>KΦ = diag(ω<sub>r</sub>²).</p>"
    "<p>With <b>proportional</b> damping each mode's energy only decays (or is fed by the "
    "force). With <b>non-proportional</b> damping the dampers also move energy between "
    "modes: release mode 3 with c<sub>1</sub> = 15 and watch the energy move to mode 1.</p>"
    "<p>The split uses the classical modes whichever <i>Method</i> is selected: the complex "
    "modes are not orthogonal in energy, so their energies do not add up to the total.</p>"
    "<p>While the ground moves (base excitation) the modes split the motion relative to the "
    "ground, x − x<sub>g</sub>, whose kinetic energy differs from T.</p>"
)

DRAG_TIP = (
    "<p><b>Pluck:</b> drag any mass sideways with the mouse and let go.</p>"
    "<p>While you hold it the force is switched off and time stands still; the other masses "
    "take the static shape a slow pull gives (every spring balanced), and the red arrow is "
    "the force your hand needs. Let go and the chain vibrates freely from that shape, "
    "which excites every mode, most of all the low ones.</p>"
    "<p>With <b>friction</b> the other masses stay put until their springs pull harder than "
    "the static friction, then slide only as far as the sliding friction lets them. The shape "
    "then depends on how you dragged: pull a mass out and back and the others stay out. Let go "
    "and the chain may not move at all.</p>"
)

PHASOR_TIP = (
    "<p>The selected mode shape ψ in the complex plane: one arrow per mass "
    "(mass colors), length = amplitude, angle = phase.</p>"
    "<p>With <i>Animate mode shapes</i> on, the arrows rotate as ψe<sup>iω<sub>d</sub>t</sup> "
    "(counterclockwise for Im λ &gt; 0, clockwise for its conjugate λ*). The circles on "
    "the real axis are the real parts, i.e. the masses' displacements.</p>"
    "<p>All arrows on one line (0° or 180° apart): a real mode, a standing wave. "
    "Arrows at other angles: the masses peak at different times.</p>"
)

RELEASE_AMPLITUDE_TIP = (
    "<p>Starting displacement of the mass that moves most when a mode is released. "
    "The other masses are scaled by the mode shape.</p>"
    "<p>Without friction the system is linear, so this changes the size of the motion but "
    "not how fast it decays; the decay rate is set by the mode's damping ratio ζ. To watch "
    "a well-damped mode, slow the simulation down (Simulation → Speed).</p>"
    "<p>With friction it does matter: friction takes a fixed amplitude out per cycle, so a "
    "small release dies out sooner. The table's <i>ζ friction</i> column is worked out at "
    "this amplitude.</p>"
)

FRICTION_FRF_NOTE = (
    "With friction the response depends on the input's size. Dash-dot: an approximate response "
    "at the Excitation panel's amplitude (describing function); a gap marks a mass that sticks."
)

TUNE_TIP = (
    "Set the drive frequency to an undamped natural frequency fₙ (resonance). "
    "The response lags the force by 90° there; the displacement peak "
    "is slightly lower, at fₙ√(1 − 2ζ²)."
)

FIT_TIP = (
    "<p>Set the plot window to show this many cycles of a mode (window = cycles / f\u2099; "
    "f<sub>d</sub> for the state-space method).</p>"
    "<p>Changing the cycle count re-fits to the last mode picked. "
    "Releasing a mode also fits to it while auto-scale is on.</p>"
)

AUTO_SCALE_TIP = (
    "On: magnify the animation and fit the plot axes to the recent motion.\n"
    "Off: freeze the current magnification and plot ranges (drag an axis to adjust)."
)

DAMPING_TIP = (
    "<p>Pick a damper, then change its c in the chain's boxes (<i>System parameters</i>), as the chain runs: each "
    "value lands every mode's exact damping ratio ζ here, from the state-space eigenvalues. The c axis is "
    "logarithmic, so try values from 0.5 to 1000 N·s/m.</p>"
    "<p>Hollow dots were landed before another change to the chain. <i>Show the curves</i> draws each mode's exact "
    "ζ over the whole range (solid) and the usual approximation, ζ = φᵀCφ/2ω with the undamped shapes (dashed).</p>"
)

TIPS = {
    "method": METHOD_TIP,
    "release.classical": RELEASE_TIP[Method.CLASSICAL] + RELEASE_FIT_TIP,
    "release.state_space": RELEASE_TIP[Method.STATE_SPACE] + RELEASE_FIT_TIP,
    "coords.classical": COORDS_TIP[Method.CLASSICAL] + ENERGY_COORDS_TIP + FORCES_COORDS_TIP,
    "coords.state_space": COORDS_TIP[Method.STATE_SPACE] + ENERGY_COORDS_TIP + FORCES_COORDS_TIP,
    "element": FORCES_COORDS_TIP,
    "compare": COMPARE_TIP,
    "friction_frf": FRICTION_FRF_TIP,
    "friction_frf_note": FRICTION_FRF_NOTE,
    "coupling": COUPLING_TIP,
    "phasor": PHASOR_TIP,
    "amplitude": RELEASE_AMPLITUDE_TIP,
    "base": BASE_TIP,
    "chirp": CHIRP_TIP,
    "tune": TUNE_TIP,
    "fit": FIT_TIP,
    "auto_scale": AUTO_SCALE_TIP,
    "preset": PRESET_TIP,
    "friction": FRICTION_TIP,
    "static": STATIC_TIP,
    "by_type": BY_TYPE_TIP,
    "by_mode": BY_MODE_TIP,
    "drag": DRAG_TIP,
    "damping": DAMPING_TIP,
}

NOTES_HTML = load_notes("background", figures=background_figures.FIGURES, trials=trials_html(TRIALS))
