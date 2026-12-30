"""The Virtual modal test's trials, practice problems, tips and notes (#478 Phase 5): Qt-free, so they gather and
export without the page (`links.NOTES_MODULES`).

A trial is a `ModalTestState`: what it leaves None or empty the page works out from the chain it follows
(`view_models.modal_test.resolve`). A trial about a mode's node sets the uniform chain, whose nodes it names. A
problem's numbers are printed round and its answer worked from them as printed; its `setup` is a state's fields,
a chain among them where it needs its own. The sample rate is the chain's (`live_modal_test.sample_rate`), so a
problem about the lines sets the block, not the rate.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.identification import Method, complexity
from ..core.measurement import Estimator, Window, impact_spectrum
from ..core.modal import modal_analysis
from ..core.model import ChainSystem
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, number, pick
from ..view_models.chain_state import elements
from ..view_models.live_modal_test import BLOCKS, Exciter, sample_rate
from ..view_models.modal_test import TAB_MEASUREMENT, TAB_MODES, ModalTestState
from ..view_models.text import number as sig
from . import modal_test_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TWO_PI = 2.0 * math.pi
UNIFORM = elements(ChainSystem.uniform())  # 1 kg, 400 N/m, 2 N·s/m: m3 is mode 2's node

TIPS = {
    "exciter": "<p>The <b>impact hammer</b> strikes the mass, a half-sine pulse as long as its tip makes it; a block "
    "starts just before each blow. A <b>shaker</b> drives it with random force: <b>random</b> without a pause "
    "(the blocks wait for the chain to settle, and need a window), or <b>burst random</b>, a burst then quiet, "
    "each block holding all of the response.</p>",
    "at": "<p>The mass the hammer strikes or the shaker drives: the FRFs measured are that column of the matrix.</p>",
    "sensors": "<p>The masses with an accelerometer: the responses measured, and the points each mode shape is "
    "known at.</p>",
    "tip": "<p>How long the hammer's blow lasts: a harder tip, a shorter blow and a wider band. The force's "
    "spectrum falls to zero at 1.5/τ<sub>p</sub>.</p>",
    "blow": "<p>The blow's peak force (the shaker's RMS is set to match). On a linear chain the FRF doesn't depend "
    "on it; with friction it does.</p>",
    "block": "<p>The samples a block holds: the lines are f<sub>s</sub>/N<sub>b</sub> apart and a block lasts "
    "N<sub>b</sub>/f<sub>s</sub>. Changing it measures again.</p>",
    "averages": "<p>How many blocks are averaged: more beats noise down, and lets the coherence show it.</p>",
    "friction": "<p>Dry friction on every mass (N): a nonlinearity the FRF can't hold. Its estimate depends on the "
    "blow, and the coherence drops with no noise at all.</p>",
    "element": "<p>The element whose mass, spring and damper the boxes show. Click a mass, spring or damper on the "
    "chain to pick it, or drag its handle there: the chain carries on from where it is, and the test starts "
    "again.</p>",
    "element_m": "<p>The picked mass, changed as the chain runs: a heavier one keeps its momentum.</p>",
    "element_k": "<p>The picked spring (spring 1 to the base), changed as the chain runs: its stretch is kept.</p>",
    "element_c": "<p>The picked damper, changed as the chain runs.</p>",
    "shown": "<p>The response whose FRF, block and strip are shown.</p>",
    "window": "<p>The window on each block: <b>none</b> for a hit that has died away, <b>Hann</b> for random that "
    "doesn't, or <b>force + exponential</b> for a hit still ringing at the block's end (the response forced to "
    "decay, which adds damping the extraction can take off again). Reprocesses the blocks already in.</p>",
    "estimator": "<p><b>H1</b> = G<sub>fx</sub>/G<sub>ff</sub> is right with noise on the response, <b>H2</b> = "
    "G<sub>xx</sub>/G<sub>xf</sub> with noise on the force. Reprocesses.</p>",
    "noise": "<p>Noise on the channel, as a share of its largest value: what a real sensor's cable and amplifier "
    "add. Reprocesses.</p>",
    "method": "<p>How the modes are read from the FRFs: <b>peak picking</b> (the peaks and their half-power "
    "points), the <b>circle fit</b> (each mode's circle in the Nyquist plane) or <b>LSCF</b> (a model fitted to "
    "every line at many orders, its poles picked on the stabilization diagram).</p>",
    "order": "<p>LSCF's highest model order. Order p gives up to p poles, so a few times the number of modes: the "
    "extra ones soak up noise and leakage.</p>",
    "correct": "<p>The exponential window moves every pole 1/τ<sub>w</sub> to the left. Moving the identified poles "
    "back gives the chain's own damping.</p>",
    "real": "<p>Fit each mode with real modal constants, the model of a proportionally damped chain, on the same "
    "poles. Where the damping isn't proportional, it can't take the modes' phases: the fit misses the FRF and the "
    "shapes' MACs fall.</p>",
    "shape": "<p>The identified mode (counted up from the lowest) whose shape the plot draws.</p>",
}
METHOD_TIPS = {  # the methods' list, each one's tip
    Method.PEAK: "<p>One mode per peak of the summed FRF magnitude. f<sub>n</sub> is the frequency "
    "line at the peak, ζ = (f<sub>2</sub> − f<sub>1</sub>)/(2f<sub>n</sub>) from where the peak falls "
    "to 1/√2 of its height, and the shape is the FRF of every response at the peak.</p>"
    "<p>Quick, and it shows why the line spacing matters: f<sub>n</sub> can only land on a line, and "
    "a peak between lines looks lower and wider (too much damping). Close or heavily damped modes "
    "merge into one peak.</p>",
    Method.CIRCLE: "<p>Near a resonance the mobility iωH traces a circle in the complex plane. The "
    "angle each measured point makes about the center depends on ω<sub>n</sub> and ζ, so both are "
    "fitted to the angles, between the frequency lines. Each response's modal constant comes from a "
    "fit around the peak, with a constant for the other modes.</p>"
    "<p>More accurate than peak picking, but still one mode at a time: it needs a few lines across "
    "each peak and well-separated modes.</p>",
    Method.LSCF: "<p><b>LSCF</b> (least-squares complex frequency; here the single-reference form, which PolyMAX extends to several references) fits one rational "
    "fraction with a common denominator to every response at once, at every model order up to the "
    "maximum. The denominator's roots are the poles.</p><p>Physical poles come back at the same "
    "frequency and damping as the order rises; poles that only fit noise wander. The "
    "<b>stabilization diagram</b> plots them all: pick the stable columns (automatically, or by "
    "clicking).</p><p><b>LSFD</b> then fits the residues of the chosen poles, plus a constant and a "
    "1/ω² term for the modes outside the band, by linear least squares.</p>",
}


CHAIN_TIP = (
    "<p>The chain under test (magnified), the accelerometers marked; the hammer's or shaker's arrow shows the force as "
    "it acts.</p><p><b>Change it as it runs:</b> drag the handle on a mass (heavier up), a spring (stiffer up) or a "
    "damper (more damping up). The motion carries on from where it is, and the test starts again: it's another "
    "chain now.</p>"
)
SHAPE_TIP = (
    "<p>The identified mode's shape in the complex plane, one dot for each accelerometer (largest entry 1), with "
    "the exact shape's entries ringed and the best-fit line through the origin dashed. A real mode's entries lie on "
    "the line: MPC 1, MPD 0°.</p>"
)
STRIP_TIP = "<p>The force and the response shown as the test runs. A dashed line marks a change.</p>"
BLOCK_TIP = (
    "<p>The block being filled: the force and the response, as the analyzer sees them. Once the averages are in, "
    "the last one as analyzed, its window drawn dashed.</p>"
)
FRF_TIP = (
    "<p>The FRF estimated from the blocks so far against the exact one (dashed): the response's acceleration per "
    "newton of force. Below, its phase and the coherence.</p>"
)


def _predict(prompt: str, choices: tuple[str, ...], answer: int, why: tuple[str, ...]) -> Prediction:
    return Prediction(prompt, choices, answer, why=why)


TRIALS = (
    ModalTestState(
        "A force at a node",
        "The hammer hits m3, which doesn't move in mode 2 of the uniform chain. Mode 2 isn't excited, drops out of "
        "every FRF, and no method can find it: the Modes tab lists three. Hit m4 and it's back.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        at=2,
        block=2048,
        tab=TAB_MODES,
        predict=_predict(
            "The hammer hits m3, which doesn't move in mode 2 of the uniform chain. How many modes can the test find?",
            ("Two", "All four", "Three"),
            2,
            (
                "Only mode 2 has its node at m3; the other three are still excited.",
                "A force at a mode's node puts nothing into it: mode 2 drops out of every FRF in the column.",
                "",
            ),
        ),
    ),
    ModalTestState(
        "Force noise: H1 against H2",
        "20 % noise on the force channel. H1 = <m>G<sub>fx</sub>/G<sub>ff</sub></m> reads low across the band: the "
        "noise adds to <m>G<sub>ff</sub></m>, and the coherence drops with it. Switch the estimator to H2, which "
        "leaves <m>G<sub>ff</sub></m> out: the peaks come back up, near the exact FRF. Then move the noise to the "
        "responses (force 0 %, response 5 %): the roles swap, H1 unbiased and H2 high, most at the antiresonances, "
        "where the response is small.",
        force_noise=20.0,
        block=2048,
        averages=10,
        predict=_predict(
            "With 20 % noise on the force channel, the FRF estimated by H1 = G<sub>fx</sub>/G<sub>ff</sub>: what does "
            "H1 do?",
            ("It's unaffected", "It reads high", "It reads low"),
            2,
            (
                "Noise on the force adds to G<sub>ff</sub>, H1's denominator, at every line, so H1 reads low.",
                "Noise on the force adds to G<sub>ff</sub>, the denominator of H1: it can only read low.",
                "",
            ),
        ),
    ),
    ModalTestState(
        "A short block",
        "<m>N<sub>b</sub></m> = 256 with no window, the modes picked from the peaks: the hit is still ringing when "
        "the block ends, so the peaks leak, low and wide, and mode 1's damping comes out too high. Lengthen the "
        "block until it holds the whole ring. Or switch to LSCF: it fits a model of the decay itself, and reads "
        "even the cut-off ring right.",
        block=256,
        window=Window.RECTANGULAR,
        method=Method.PEAK,
        tab=TAB_MODES,
        predict=_predict(
            "N<sub>b</sub> = 256 and no window: the response is still ringing when the block ends. How does the "
            "damping read from the peaks come out?",
            ("About right", "Too low", "Too high"),
            2,
            (
                "The block ends while the response still rings: leakage widens the peaks, and the half-power "
                "points read the width as damping.",
                "Cutting the ringing off spreads the peak out, low and wide, and a wide peak looks more damped, not "
                "less.",
                "",
            ),
        ),
    ),
    ModalTestState(
        "The exponential window's damping",
        "The same short block under the force + exponential window, down to 5 % at the block's end: <then>the ring dies "
        "inside the block and the leakage goes, but every mode gains <m>Δζ = 1/τ<sub>w</sub>ω<sub>n</sub></m>, "
        "mode 1's damping read about three times too high. Tick <i>Remove the window's damping</i>: the poles move "
        "back by <m>1/τ<sub>w</sub></m>, and the damping comes out right.",
        block=256,
        window=Window.FORCE_EXPONENTIAL,
        exp_end=5.0,
        correct=False,
        tab=TAB_MODES,
    ),
    ModalTestState(
        "Burst random needs no window",
        "A shaker's burst of random force, then quiet: <then>each block holds the whole response, as a hit's does, so it "
        "needs no window and reads the FRF as closely. Switch to continuous random: the blocks wait for the chain to "
        "settle, and need Hann's window.",
        exciter=Exciter.BURST,
        block=2048,
    ),
    ModalTestState(
        "Friction: the linearity check",
        "0.5 N of friction on every mass, a light 20 N blow: friction holds the ringing back, so the peaks come out "
        "low and wide, and the coherence drops with no noise at all. Hit harder (200 N): the peaks grow taller and "
        "sharper, toward the exact frictionless FRF. A linear chain's FRF doesn't depend on the blow.",
        friction=0.5,
        blow=20.0,
        block=2048,
        averages=3,
        predict=_predict(
            "With friction on every mass, you measured with a 20 N blow. Hit ten times harder, 200 N: how do the "
            "FRF's peaks change?",
            ("They stay the same", "Lower and wider", "Taller and sharper"),
            2,
            (
                "That's a linear chain: an FRF is the same at any level. Friction's force doesn't grow with the "
                "blow, so it holds a light ring back more.",
                "Friction takes a fixed force off: it matters less as the blow grows, not more.",
                "",
            ),
        ),
    ),
    ModalTestState(
        "Two accelerometers",
        "Accelerometers on m1 and m2 only. <then>The test still finds the four modes, but each shape is known at two "
        "points: four shapes can't all look different there, and the MAC matrix lights up off its diagonal. Add a "
        "sensor at a time and watch it clear.",
        sensors=(0, 1),
        tab=TAB_MODES,
    ),
    ModalTestState(
        "One damper at the base: complex modes",
        "All the chain's damping in one 20 N·s/m damper, between the ground and <m>m<sub>1</sub></m>: not "
        "proportional, so the modes are complex. Fitted with complex modes, every shape matches (MAC 1) and the "
        "Modes tab's MPC column shows how complex each is, mode 3 most (0.2): its entries spread off a line in the "
        "shape's plot. Tick <i>Real modes</i>: on the same poles, the fit can't take the phases, misses the FRF by "
        "7 % and reads mode 3's shape at a MAC of 0.70.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=(20.0, 0.0, 0.0, 0.0),
        shape=3,
        tab=TAB_MODES,
        predict=_predict(
            "One damper at the base, the chain's damping not proportional. Fitted with real modes (each mode's "
            "constants real), how do the shapes come out?",
            ("As well as with complex modes", "The lowest mode's worst", "Some read wrong, the most complex worst"),
            2,
            (
                "A real-mode fit can't give the masses different phases, and these modes have them.",
                "Mode 1 is nearly real (MPC 0.99): the fit misses most where a mode is most complex.",
                "",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
def _half_power(rng: np.random.Generator) -> Question:
    fn, zeta = pick(rng, (1.105, 3.183, 4.877, 5.982)), pick(rng, (0.01, 0.02, 0.025, 0.05))
    f1, f2 = (float(number(fn * (1 + sign * zeta), 4)) for sign in (-1, 1))
    z = (f2 - f1) / (2 * fn)
    return Question(
        f"A measured FRF peaks at {number(fn, 4)} Hz, and its magnitude is 1/√2 of the peak at {number(f1, 4)} Hz and "
        f"{number(f2, 4)} Hz. What damping ratio do the half-power points give?",
        z,
        f"ζ ≈ (f₂ − f₁)/2f<sub>n</sub> = ({number(f2, 4)} − {number(f1, 4)})/(2 × {number(fn, 4)}) = {number(z)}.",
    )


def _lines(rng: np.random.Generator) -> Question:
    fn, zeta = pick(rng, (1.105, 3.183, 4.877)), pick(rng, (0.005, 0.01, 0.02, 0.05))
    fs, block = pick(rng, (10, 15, 20, 25)), int(pick(rng, (256, 512, 1024, 2048)))
    width = 2 * zeta * fn
    lines = width * block / fs
    return Question(
        f"A mode at {number(fn, 4)} Hz with ζ = {sig(zeta, 6)}, measured at f<sub>s</sub> = {sig(fs, 6)} Hz in blocks "
        f"of N<sub>b</sub> = {block}. How many spectral lines fall across its half-power bandwidth?",
        lines,
        f"The lines are Δf = f<sub>s</sub>/N<sub>b</sub> = {number(fs / block)} Hz apart (the block lasts "
        f"{number(block / fs)} s); the bandwidth is 2ζf<sub>n</sub> = {number(width)} Hz, so {number(lines)} lines. "
        "Under four, the peak comes out too low and looks too damped.",
        unit="lines",
        tolerance=0.02,
        setup=dict(block=block, tab=TAB_MEASUREMENT),
    )


def _exp_window(rng: np.random.Generator) -> Question:
    fs, block = pick(rng, (10, 20, 25)), int(pick(rng, (512, 1024, 2048)))
    end, fn = pick(rng, (1, 5, 10, 20)), pick(rng, (1.105, 3.183, 5.982))
    T = block / fs
    tau = T / math.log(100 / end)
    dz = 1 / (tau * TWO_PI * fn)
    return Question(
        f"An impact test at f<sub>s</sub> = {sig(fs, 6)} Hz, N<sub>b</sub> = {block}, with an exponential window that "
        f"has fallen to {sig(end, 6)} % at the block's end. How much damping ratio does it add to the mode at "
        f"{number(fn, 4)} Hz?",
        100 * dz,
        f"T = N<sub>b</sub>/f<sub>s</sub> = {number(T)} s and e<sup>−T/τ<sub>w</sub></sup> = {sig(end / 100, 6)}, so "
        f"τ<sub>w</sub> = T/ln({number(100 / end)}) = {number(tau)} s. Every pole moves 1/τ<sub>w</sub> left: "
        f"Δζ = 1/(τ<sub>w</sub>ω) = 1/({number(tau)} × {number(TWO_PI * fn)}) = {number(100 * dz)} %.",
        unit="%",
        tolerance=0.02,
        setup=dict(block=block, exp_end=float(end), window=Window.FORCE_EXPONENTIAL, tab=TAB_MODES),
    )


def _tip(rng: np.random.Generator) -> Question:
    tip, f = (  # u = 2fτ from 0.6 to 1.2: well down the roll-off, short of its first zero at 1.5
        (10, 40),
        (20, 20),
        (20, 30),
        (50, 6),
        (50, 10),
        (50, 12),
        (100, 4),
        (100, 6),
        (200, 2),
        (200, 3),
    )[int(rng.integers(10))]
    down = -20 * math.log10(float(impact_spectrum(tip / 1000, np.array([float(f)]))[0]))
    u = 2 * f * tip / 1000
    return Question(
        f"A hammer's tip makes a {sig(tip, 6)} ms half-sine pulse. How many dB below its level at 0 Hz is the force's "
        f"spectrum at {sig(f, 6)} Hz?",
        down,
        f"A half-sine of length τ<sub>p</sub> has |F(f)|/F(0) = |cos(πu/2)/(1 − u²)|, u = 2fτ<sub>p</sub> = "
        f"{number(u)}: {number(10 ** (-down / 20))}, {number(down)} dB down. It first reaches zero at "
        f"1.5/τ<sub>p</sub> = {number(1500 / tip)} Hz.",
        unit="dB",
        tolerance=0.03,
        setup=dict(tip=float(tip), tab=TAB_MEASUREMENT),
    )


def _coherence(rng: np.random.Generator) -> Question:
    h1, ratio = pick(rng, (0.5, 1.2, 2.0, 3.5)), pick(rng, (1.02, 1.05, 1.1, 1.25))
    h2 = float(number(h1 * ratio))
    g = h1 / h2
    return Question(
        f"At one frequency, H1 reads {sig(h1, 6)} (m/s²)/N and H2 reads {number(h2)} (m/s²)/N (same phase). What is "
        "the coherence there?",
        g,
        f"γ² = |G<sub>xf</sub>|²/(G<sub>ff</sub>G<sub>xx</sub>) = H1/H2 = {sig(h1, 6)}/{number(h2)} = {number(g)}.",
    )


def _alias(rng: np.random.Generator) -> Question:
    f, fs = pick(rng, (4.877, 5.982)), pick(rng, (7, 8, 9))
    seen = abs(f - fs * round(f / fs))
    return Question(
        f"A mode at {number(f, 4)} Hz, sampled at {sig(fs, 6)} Hz with no anti-alias filter. At what frequency does "
        "it appear?",
        seen,
        f"It's above the Nyquist frequency f<sub>s</sub>/2 = {sig(fs / 2, 6)} Hz, so it folds back to "
        f"|f − kf<sub>s</sub>| = |{number(f, 4)} − {sig(fs, 6)}| = {number(seen)} Hz, looking like a real mode "
        "there. The analyzer's filters stop it: this page's always run.",
        unit="Hz",
    )


def _node(rng: np.random.Generator) -> Question:
    return Question(
        "The uniform 4-mass chain is hit at m3, which doesn't move in mode 2. How many modes can the test find?",
        0,
        "Three: a force at a mode's node puts nothing into it, so mode 2 drops out of every FRF in the column. Hit "
        "m4 and it's back.",
        choices=("Three", "All four", "Two"),
        why=(
            "",
            "A force at a mode's node puts nothing into it: mode 2 drops out of every FRF in the column.",
            "Only mode 2 has its node at m3; the other three are still excited.",
        ),
        setup=dict(**UNIFORM, at=2, block=2048, tab=TAB_MODES),
        predict=True,
    )


def _force_noise(rng: np.random.Generator) -> Question:
    return Question(
        "5 % noise on the force channel, the FRF estimated by H1. What does H1 do at the resonances?",
        0,
        "It reads low: noise on the force adds to G<sub>ff</sub>, the denominator of H1 = "
        "G<sub>fx</sub>/G<sub>ff</sub>, at every line, and the coherence drops with it. H2 leaves it out.",
        choices=("It reads low", "It reads high", "It's unaffected"),
        why=(
            "",
            "Noise on the force adds to G<sub>ff</sub>, the denominator of H1 = G<sub>fx</sub>/G<sub>ff</sub>: it can "
            "only read low.",
            "Noise on the force adds to G<sub>ff</sub>, H1's denominator, at every line, so H1 reads low.",
        ),
        setup=dict(force_noise=5.0, estimator=Estimator.H1, tab=TAB_MEASUREMENT),
        predict=True,
    )


def _short_block(rng: np.random.Generator) -> Question:
    return Question(
        "An impact test with N<sub>b</sub> = 256 and no window: the response is still ringing when the block ends. "
        "How does the identified damping come out?",
        0,
        "Too high: the block cuts the ringing off, the peaks leak, low and wide, and a wide peak looks damped.",
        choices=("Too high", "Too low", "About right"),
        why=(
            "",
            "Cutting the ringing off spreads the peak out, low and wide, and a wide peak looks more damped, not less.",
            "The block ends while the response still rings: leakage widens the peaks, and the fit reads the width as "
            "damping.",
        ),
        setup=dict(block=256, window=Window.RECTANGULAR, tab=TAB_MODES),
        predict=True,
    )


def _one_average(rng: np.random.Generator) -> Question:
    return Question(
        "A test with 5 % noise on the response, but only one average. What does the coherence read?",
        0,
        "1 at every frequency: with one block, |XF*|² = |X|²|F|² exactly, whatever the noise. It takes several "
        "averages before noise can show.",
        choices=("1 at every frequency", "Low at the antiresonances", "Low everywhere"),
        why=(
            "",
            "That's what several averages show. With one block |XF*|² = |X|²|F|² exactly, so the coherence is 1 "
            "whatever the noise.",
            "With one block the coherence is 1 by its definition: it takes several averages before noise can show.",
        ),
        setup=dict(averages=1, response_noise=5.0, tab=TAB_MEASUREMENT),
        predict=True,
    )


def _modes_of(system: ChainSystem) -> tuple[float, float]:
    """The chain's narrowest half-power width (Hz) and its sample rate on this page."""
    result = modal_analysis(system)
    modes = [m.damped for m in result.modes if m.damped is not None]
    return min(2 * d.zeta * d.fn_hz for d in modes), sample_rate(result)


def _acquisition_spec(rng: np.random.Generator) -> Question:
    c = pick(rng, (1.0, 2.0, 4.0))
    chain = elements(ChainSystem.uniform(damping=c))
    given = ChainSystem.uniform(damping=c)
    width, fs = _modes_of(given)
    block = min(b for b in BLOCKS if b >= 4 * fs / width)
    longest = math.ceil(1.2 * 10 * block / fs / 60)  # minutes: a fifth over 10 averages of the design's blocks

    def goal(s: ModalTestState) -> tuple[Requirement, ...]:
        system = s.chain()
        same = system is not None and system.same_as(given)
        w, rate = _modes_of(system) if system is not None else (width, fs)
        return (
            Requirement(f"The uniform 4-mass chain, {sig(c, 6)} N·s/m dampers", f"{len(s.masses)} masses", same),
            at_least("Lines across the narrowest half-power width", w * s.block / rate, 4),
            at_least("Averages", s.averages, 10),
            at_most("The test's time, averages × T", s.averages * s.block / rate / 60, longest, "min"),
        )

    return Question(
        f"The uniform 4-mass chain (1 kg, 400 N/m, {sig(c, 6)} N·s/m each) is to be hammer tested at "
        f"f<sub>s</sub> = {sig(fs, 6)} Hz with four or more lines across each mode's half-power width and at least 10 "
        f"averages, in no more than {sig(longest, 6)} minutes. Choose the block and the averages.",
        0,
        f"Mode 1 is the narrowest, 2ζf<sub>n</sub> = {number(width)} Hz, so a block must last 4/{number(width)} = "
        f"{number(4 / width)} s or more: N<sub>b</sub> ≥ {number(4 * fs / width)} at {sig(fs, 6)} Hz, so {block}, "
        f"{number(block / fs)} s a block, {number(10 * block / fs / 60)} minutes for 10 averages. A longer block "
        "would take too long.",
        setup=dict(**chain, block=256, averages=5, tab=TAB_MEASUREMENT),
        goal=goal,
        design=dict(**chain, block=block, averages=10, tab=TAB_MEASUREMENT),
    )


def _mpc(rng: np.random.Generator) -> Question:
    re_ = pick(rng, (-0.8, -0.5, 0.5, 0.8))
    im = pick(rng, (0.1, 0.2, 0.3, 0.5))
    psi = np.array([1.0, complex(re_, im)])
    mpc = complexity(psi).mpc
    return Question(
        f"A measured mode shape of two entries, ψ = (1, {sig(re_, 6)} + {sig(im, 6)}i). What is its MPC?",
        mpc,
        f"s<sub>xx</sub> = Σ(Re ψ)² = {number(1 + re_**2)}, s<sub>yy</sub> = Σ(Im ψ)² = {number(im**2)}, "
        f"s<sub>xy</sub> = Σ Re ψ Im ψ = {number(re_ * im)}; MPC = [(s<sub>xx</sub> − s<sub>yy</sub>)² + "
        f"4s<sub>xy</sub>²]/(s<sub>xx</sub> + s<sub>yy</sub>)² = {number(mpc)}. (1 for a real mode.)",
        tolerance=0.01,
    )


def _mac(rng: np.random.Generator) -> Question:
    b = pick(rng, (0.5, 1, 1.5, 2))
    im = pick(rng, (0.5, 1, 1.5))
    phi = np.array([1.0, b])
    psi = np.array([1.0, complex(b, im)])
    mac = abs(phi @ psi) ** 2 / float(phi @ phi) / float(np.real(np.vdot(psi, psi)))
    return Question(
        f"A real shape φ = (1, {sig(b, 6)}) against an identified complex one ψ = (1, {sig(b, 6)} + {sig(im, 6)}i). "
        "What is their MAC?",
        mac,
        f"MAC = |φᴴψ|²/(φᴴφ ψᴴψ): φᴴψ = {number(1 + b * b)} + {number(b * im)}i, |φᴴψ|² = "
        f"{number(abs(phi @ psi) ** 2)}; φᴴφ = {number(1 + b * b)}, ψᴴψ = {number(1 + b * b + im * im)}: "
        f"{number(mac)}.",
        tolerance=0.005,
    )


PROBLEMS = tuple(
    Problem(key, title, "test_page", f"See {page_link('test_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("half-power", "Damping from the half-power points", "extraction", "Modal parameter extraction", _half_power),
        ("lines", "Lines across a peak", "leakage", "Blocks, the DFT and leakage", _lines),
        ("exp-window", "The exponential window's damping", "excitation", "Excitation", _exp_window),
        ("tip", "A hammer tip's spectrum", "excitation", "Excitation", _tip),
        ("coherence", "Coherence from H1 and H2", "estimators", "Averaging and estimators", _coherence),
        ("alias", "Where a mode aliases", "sampling", "Sampling", _alias),
        ("node", "Predict: a force at a node", "measured", "What is measured, and where", _node),
        ("force-noise", "Predict: force noise", "estimators", "Averaging and estimators", _force_noise),
        ("short-block", "Predict: a short block", "leakage", "Blocks, the DFT and leakage", _short_block),
        ("one-average", "Predict: one average", "estimators", "Averaging and estimators", _one_average),
        (
            "acquisition-spec",
            "Spec: a block and the averages",
            "leakage",
            "Blocks, the DFT and leakage",
            _acquisition_spec,
        ),
        ("mpc", "MPC of a shape", "complex-modes", "Complex modes", _mpc),
        ("mac", "MAC of two shapes", "complex-modes", "Complex modes", _mac),
    )
)

NOTES_HTML = load_notes("modal_test", figures=modal_test_figures.FIGURES, trials=trials_html(TRIALS))
