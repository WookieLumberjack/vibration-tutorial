"""Operational modal analysis's trials, practice problems, tips and notes (#478 Phase 5): Qt-free, so they gather
and export without the page (`links.NOTES_MODULES`).

A trial is an `OmaState`: what it leaves empty the page works out from the chain it follows
(`view_models.oma.resolve`). A trial whose note names the chain's modes sets the uniform chain. A problem's numbers
are printed round and its answer worked from them as printed; its `setup` is a state's fields, a chain among them
where it needs its own. The sample rate is the chain's (`live_modal_test.sample_rate`), so a problem about the
lines sets the block, not the rate.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.modal import modal_analysis
from ..core.model import ChainSystem
from ..core.oma import Colour
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded
from ..view_models.chain_state import elements
from ..view_models.live_modal_test import sample_rate
from ..view_models.live_oma import BLOCKS
from ..view_models.oma import TAB_MODES, TAB_SPECTRUM, OmaState
from ..view_models.text import number as sig
from . import oma_figures
from .links import load_notes, page_link
from .trials_text import trials_html

UNIFORM = elements(ChainSystem.uniform())  # 1 kg, 400 N/m, 2 N·s/m: m3 is mode 2's node
DEFAULT = dict(UNIFORM)

TIPS = {
    "forces": "<p>Where the ambient forces act: independent random forces on every mass (wind, traffic, people: "
    "what OMA assumes), or on one mass only. A mode with a node there isn't excited, and no method finds it. "
    "Nobody measures them: they're drawn on the picked mass, never recorded.</p>",
    "colour": "<p>The forces' spectrum. OMA assumes it is flat (white) over the modes, so the responses' spectra "
    "are the structure's. Low-passed at the corner, the modes above it are barely driven and sink toward the "
    "sensors' noise.</p>",
    "machine": "<p>A machine running on m1: a sine force at this frequency (0: none) and amplitude (each random "
    "force is 1 N RMS). Its response is a sharp peak, a pole with next to no damping: it looks like a lightly "
    "damped mode. A peak whose filtered response has a kurtosis near 1.5 (a sine's; a mode's random response "
    "has 3) is crossed out as a harmonic.</p>",
    "sensors": "<p>The masses with an accelerometer: the responses recorded, and the points each mode shape is "
    "known at. Changing them records again.</p>",
    "duration": "<p>How long the structure is recorded, once it has settled. OMA needs long records, a thousand "
    "periods of the slowest mode or more: the input is unknown and random, and only averaging many blocks makes "
    "the spectra smooth. A longer record only goes on; a shorter one stops.</p>",
    "block": "<p>Samples per block in Welch's averaging: the lines are f<sub>s</sub>/N<sub>b</sub> apart. A long "
    "block resolves narrow peaks and leaks less, so the damping comes out right; a short one gives more blocks "
    "to average, so the spectra are smoother. Reprocesses the record.</p>",
    "noise": "<p>Random noise on each sensor, a percentage of its channel's RMS. It fills the troughs between the "
    "peaks, and the weakest modes sink into it. Reprocesses the record.</p>",
    "element": "<p>The element whose mass, spring and damper the boxes show, and whose mass's forces are drawn. "
    "Click a mass, spring or damper on the chain to pick it, or drag its handle there: the chain carries on "
    "from where it is, and the record starts again.</p>",
    "element_m": "<p>The picked mass, changed as the chain runs: a heavier one keeps its momentum.</p>",
    "element_k": "<p>The picked spring (spring 1 to the base), changed as the chain runs: its stretch is kept.</p>",
    "element_c": "<p>The picked damper, changed as the chain runs.</p>",
    "mode": "<p>The peak whose EFDD fit is drawn, counted up from the lowest.</p>",
}
CHAIN_TIP = (
    "<p>The chain, shaken by forces nobody measures; the squares are the accelerometers. The arrow is the force on "
    "the picked mass. Click an element to pick it; drag a mass's, spring's or damper's handle to change it as it "
    "runs.</p>"
)
FORCES_TIP = (
    "<p>The forces on the picked mass now, a row each: the spring and the damper below it and above, the ambient "
    "force (drawn here, never measured) and, on m1, the machine's. The dashed row is their sum, m·ẍ.</p>"
)
STRIP_TIP = (
    "<p>Each accelerometer's signal as the chain runs: all OMA has. It looks like noise; the modes are in its "
    "spectra. A dashed line marks a change.</p>"
)
SV_TIP = (
    "<p>The singular values of the responses' cross-spectral matrix at each line, averaged over the blocks in so "
    "far: s₁ bold, the rest gray. Near a mode the matrix is that mode's alone, so s₁ peaks at every mode and the "
    "rest stay low. Dotted lines: the exact natural frequencies. The shaded bells are each mode's lines for EFDD; "
    "a crossed peak is a harmonic. Click near a peak to add or drop it.</p>"
)
MODES_TIP = (
    "<p>Each exact mode as EFDD (from s₁'s bells) and SSI-cov (from the responses' correlations) find it, colored "
    "by the error: green within 0.5 % in f<sub>n</sub> and 10 % in ζ, amber 2 % and 30 %. Hover for the errors and "
    "the MAC.</p>"
)
EFDD_TIP = (
    "<p>The picked peak's bell (the lines round it whose first singular vector looks like the peak's), and its "
    "autocorrelation, the bell taken back to the time domain: a decaying cosine. The circled extremes give the "
    "decay (dashed), the zero crossings the frequency.</p>"
)
STAB_TIP = (
    "<p>SSI's poles at every model order, over s₁ (gray). Physical modes stay put as the order rises and form "
    "columns; noise poles scatter. The poles used are ringed. <b>Click</b> a pole to use it or drop it.</p>"
)


def _predict(prompt: str, choices: tuple[str, ...], answer: int, why: tuple[str, ...]) -> Prediction:
    return Prediction(prompt, choices, answer, why=why)


TRIALS = (
    OmaState(
        "A short record",
        "Ten minutes instead of an hour: four blocks to average, so <then>s₁ is rough and EFDD's damping scatters from "
        "record to record (mode 1's comes out about half the exact one on the first). Press <i>Record again</i> a "
        "few times and watch the Modes tab.",
        duration=600.0,
        tab=TAB_MODES,
    ),
    OmaState(
        "Short blocks",
        "Blocks of 512 samples, an eighth as long: smooth spectra but lines eight times coarser, and the Hann "
        "window's leakage widens every peak: mode 1's damping comes out nearly twice the exact one.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        block=512,
        tab=TAB_MODES,
        predict=_predict(
            "Blocks an eighth as long: smoother spectra, coarser lines. What happens to mode 1's damping?",
            ("It comes out right, only noisier", "It comes out too low", "It comes out too high"),
            2,
            (
                "Short blocks do lower the scatter, but they bias the estimate: the coarse lines and leakage widen "
                "the peak, raising ζ.",
                "Coarse lines and the Hann window's leakage widen the peak, and a wide peak reads as more damping.",
                "",
            ),
        ),
    ),
    OmaState(
        "Forces at m3 only",
        "On the uniform chain m3 sits on a node of mode 2: the forces do no work on it, so it isn't excited and "
        "s₁ has no peak there. Neither method finds it.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        forces=3,
        predict=_predict(
            "The ambient forces on m3 alone, which sits on a node of mode 2. What does FDD find of mode 2?",
            ("It, as usual", "It, with too much damping", "It, twice over", "Nothing: it isn't excited"),
            3,
            (
                "OMA finds only the modes the ambient forces excite, and a force at a node excites none of that mode.",
                "A force at the node does no work on the mode: it isn't excited at all, so there's no peak to fit.",
                "A force at its node doesn't excite mode 2 at all, so there's nothing to find, let alone twice.",
                "",
            ),
        ),
    ),
    OmaState(
        "Colored forces",
        "Forces low-passed at 1.6 Hz, just above mode 1: <then>the higher modes are barely driven, and the top of the band "
        "sinks into the sensors' noise. EFDD loses mode 4 and takes a bump of noise near the band's edge for a mode "
        "(an extra, with next to no damping); SSI, fitting the correlations, still finds all four.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        colour=Colour.LOW_PASS,
        corner=1.6,
        tab=TAB_MODES,
    ),
    OmaState(
        "Noisy sensors",
        "Noise at twice each channel's RMS fills the troughs between the peaks: <then>modes 3 and 4's bells drown in it, "
        "and EFDD's damping for them comes out a hundred times too low. SSI's, from the correlations the noise "
        "barely touches past zero lag, holds.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        noise=200.0,
        tab=TAB_MODES,
    ),
    OmaState(
        "SSI on close, damped modes",
        "On the uniform chain modes 3 and 4 are close and heavily damped: <then>their bells overlap and cut each other "
        "short, and EFDD's damping for mode 4 comes out less than half the exact one. SSI fits every mode at once, "
        "and gets it within a few percent. Its poles are on the Stabilization tab.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        tab=TAB_MODES,
    ),
    OmaState(
        "A machine running",
        "A sine force on m1 halfway between modes 1 and 2: a sharp peak with almost no damping, like a lightly "
        "damped mode. Its filtered response has a kurtosis of about 1.5, a sine's, so it is crossed out.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        machine="between",
        machine_force=1.0,
        predict=_predict(
            "A machine on m1, a sine between the chain's first two modes. What does FDD make of it?",
            (
                "It shifts the modes beside it",
                "A broad bump",
                "Nothing: a sine isn't random",
                "A sharp, nearly undamped peak, like a mode",
            ),
            3,
            (
                "A sine is a force, not part of the structure: it adds its own peak and leaves the modes where they "
                "were.",
                "A sine is a single frequency: in s₁ it's a sharp peak, narrower than any mode's.",
                "FDD sees the spectrum, and a sine puts all its power into one line: a sharp peak, like a lightly "
                "damped mode.",
                "",
            ),
        ),
    ),
    OmaState(
        "A machine near a mode",
        "The sine 2 % above mode 2, three times as strong: <then>FDD's peak there is the sine's (crossed out, kurtosis "
        "near 1.5), and mode 2 hides under it. SSI fits mode 2 beside the sine.",
        masses=UNIFORM["masses"],
        springs=UNIFORM["springs"],
        dampers=UNIFORM["dampers"],
        machine="near",
        machine_force=3.0,
        tab=TAB_MODES,
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _uniform(n: int, c: float) -> dict:
    return dict(masses=(1.0,) * n, springs=(400.0,) * n, dampers=(c,) * n)


def _welch_blocks(samples: int, block: int) -> int:
    """Welch's half-overlapping blocks in `samples`, as `cross_spectra` counts them."""
    hop = max(1, round(block * 0.5))
    return (samples - block) // hop + 1 if samples >= block else 0


def _line_spacing(rng: np.random.Generator) -> Question:
    fs, block = pick(rng, (10, 19, 25, 50, 100)), int(pick(rng, BLOCKS[1:]))
    return Question(
        f"Responses sampled at {sig(fs, 6)} Hz are cut into Welch blocks of {block} samples. How far apart are the "
        "lines of their cross-spectral matrix?",
        1000 * fs / block,
        f"Δf = f<sub>s</sub>/N<sub>b</sub> = {sig(fs, 6)}/{block} = {number(fs / block)} Hz, {number(1000 * fs / block)} "
        "mHz: the record's block lasts N<sub>b</sub>/f<sub>s</sub>, and the lines are its reciprocal apart.",
        unit="mHz",
        setup=dict(**DEFAULT, block=block),
    )


def _blocks(rng: np.random.Generator) -> Question:
    fs, block = pick(rng, (10, 19, 20, 50)), int(pick(rng, (1024, 2048, 4096)))
    minutes = pick(rng, (10, 20, 30, 60))
    samples = round(60 * minutes * fs)
    count = _welch_blocks(samples, block)
    return Question(
        f"A {sig(minutes, 6)}-minute record sampled at {sig(fs, 6)} Hz, Welch's blocks {block} samples long, overlapping by "
        "half. How many blocks does the estimate average?",
        count,
        f"{samples} samples; each block starts {block // 2} after the last, so (N − N<sub>b</sub>)/(N<sub>b</sub>/2) "
        f"+ 1 = ({samples} − {block})/{block // 2} + 1, rounded down: {count}.",
        unit="blocks",
        tolerance=0.005,
    )


def _record_length(rng: np.random.Generator) -> Question:
    fn, periods = pick(rng, (0.2, 0.5, 1.1, 2, 4)), pick(rng, (1000, 2000))
    return Question(
        f"A structure's slowest mode is at {sig(fn, 6)} Hz. How many minutes of ambient record does OMA's rule of thumb, "
        f"{sig(periods, 6)} periods of the slowest mode, ask for?",
        periods / fn / 60,
        f"{sig(periods, 6)} periods of {number(1 / fn)} s: {number(periods / fn)} s, {number(periods / fn / 60)} min. The "
        "input is random and unknown, so only many averages make the spectra smooth.",
        unit="min",
    )


def _line_error(rng: np.random.Generator) -> Question:
    fn, fs, block = pick(rng, (1.1, 2.5, 4.0, 7.5)), pick(rng, (19, 25, 50)), int(pick(rng, (512, 1024, 2048)))
    worst = 100 * fs / block / 2 / fn
    return Question(
        f"FDD picks a mode at {sig(fn, 6)} Hz to the nearest line, sampling at {sig(fs, 6)} Hz with {block}-sample blocks. "
        "What is the largest error in its frequency, as a percentage of it?",
        worst,
        f"The lines are {number(fs / block)} Hz apart, so the nearest is at most half that, {number(fs / block / 2)} "
        f"Hz, off: {number(worst)} % of {sig(fn, 6)} Hz. (EFDD's zero crossings refine it.)",
        unit="%",
    )


def _efdd_damping(rng: np.random.Generator) -> Question:
    zeta, n = pick(rng, (0.005, 0.01, 0.02, 0.05)), int(pick(rng, (3, 5, 10)))
    ratio = rounded(math.exp(math.tau * zeta * n / math.sqrt(1 - zeta * zeta)), 3)
    delta = math.log(ratio) / n
    z = delta / math.sqrt(4 * math.pi**2 + delta * delta)
    return Question(
        f"A mode's EFDD autocorrelation falls from one peak to the peak {n} periods later by a factor of "
        f"{number(ratio)}. What damping ratio does that give?",
        100 * z,
        f"As in a free decay: δ = ln({number(ratio)})/{n} = {number(delta)} per period, and ζ = δ/√(4π² + δ²) = "
        f"{number(100 * z)} % (δ/2π = {number(100 * delta / math.tau)} % for light damping).",
        unit="%",
        setup=dict(**DEFAULT, tab=TAB_MODES),
    )


def _kurtosis(rng: np.random.Generator) -> Question:
    sine, noise = pick(rng, (0.5, 1, 2, 3)), pick(rng, (0.5, 1, 2))
    p = sine * sine / (noise * noise)
    k = (1.5 * p * p + 6 * p + 3) / (p + 1) ** 2
    return Question(
        f"Filtered round a peak, the response is a sine of {sig(sine, 6)} RMS plus independent Gaussian noise of {sig(noise, 6)} "
        "RMS. What is its kurtosis E[x⁴]/E[x²]²?",
        k,
        f"A sine's E[s⁴] is 1.5 σ<sub>s</sub>⁴ and a Gaussian's 3 σ<sub>g</sub>⁴; with the cross term 6 σ<sub>s</sub>²"
        f"σ<sub>g</sub>², and p = σ<sub>s</sub>²/σ<sub>g</sub>² = {number(p)}: K = (1.5p² + 6p + 3)/(p + 1)² = "
        f"{number(k)}, between the sine's 1.5 and a mode's 3.",
        setup=dict(**DEFAULT, machine_hz=2.144, machine_force=1.0),
    )


def _node(rng: np.random.Generator) -> Question:
    return Question(
        "On the uniform four-mass chain, mode 2 has a node at m3. With the ambient forces on m3 alone, what does FDD "
        "find of mode 2?",
        0,
        "Nothing: a force at a node does no work on the mode, so it isn't excited and s₁ has no peak there. "
        "OMA needs the forces spread over the structure.",
        choices=("Nothing: it isn't excited", "It, with too much damping", "It, as usual", "It, twice over"),
        why=(
            "",
            "A force at the node does no work on the mode: it isn't excited at all, so there's no peak to fit.",
            "OMA finds only the modes the ambient forces excite, and a force at a node excites none of that mode.",
            "A force at its node doesn't excite mode 2 at all, so there's nothing to find, let alone twice.",
        ),
        setup=dict(**DEFAULT, forces=3, tab=TAB_SPECTRUM),
        predict=True,
    )


def _short_blocks(rng: np.random.Generator) -> Question:
    return Question(
        "EFDD's blocks are made short (512 samples at 20 Hz) on the uniform chain, its first mode lightly damped. "
        "What happens to that mode's damping?",
        0,
        "It comes out too high (about 3.3 % against 1.7 %): the lines are coarse beside the peak, and the Hann "
        "window's leakage widens it. Long blocks resolve it.",
        choices=("It comes out too high", "It comes out too low", "It comes out right, only noisier"),
        why=(
            "",
            "Coarse lines and the Hann window's leakage widen the peak, and a wide peak reads as more damping.",
            "Short blocks do lower the scatter, but they bias the estimate: the coarse lines and leakage widen the "
            "peak, raising ζ.",
        ),
        setup=dict(**DEFAULT, block=512, tab=TAB_MODES),
        predict=True,
    )


def _machine(rng: np.random.Generator) -> Question:
    return Question(
        "A machine runs on m1, a sine between the uniform chain's second and third modes (at 4 Hz). What does FDD "
        "make of it?",
        0,
        "A sharp peak with almost no damping, just like a very lightly damped mode. Its filtered response's "
        "kurtosis, about 1.5 (a sine's; a mode's is 3), gives it away, and the page crosses it out.",
        choices=(
            "A sharp, nearly undamped peak, like a mode",
            "Nothing: a sine isn't random",
            "A broad bump",
            "It shifts the modes beside it",
        ),
        why=(
            "",
            "FDD sees the spectrum, and a sine puts all its power into one line: a sharp peak, like a lightly "
            "damped mode.",
            "A sine is a single frequency: in s₁ it's a sharp peak, narrower than any mode's.",
            "A sine is a force, not part of the structure: it adds its own peak and leaves the modes where they were.",
        ),
        setup=dict(**DEFAULT, machine_hz=4.0, machine_force=1.0),
        predict=True,
    )


def _harmonic_block(rng: np.random.Generator) -> Question:
    return Question(
        "With a machine's sine on the structure, Welch's block is doubled. What happens to the sine's peak in s₁, "
        "against a mode's?",
        0,
        "The sine's about doubles: its power sits in one line however fine, so finer lines make it taller. A mode's is a density, and grows only until its peak is "
        "resolved.",
        choices=(
            "The sine's grows about twice; the mode's much less",
            "Both stay the same",
            "Both double",
            "The mode's grows; the sine's stays",
        ),
        why=(
            "",
            "A sine's power sits in one line however fine, so finer lines make it taller; a mode's is a density, "
            "and stays once resolved.",
            "A mode's peak is a density: once the lines resolve it, finer ones don't raise it. Only the sine's, all "
            "in one line, doubles.",
            "It's the other way round: the sine's power, in one line, rises as the lines narrow; the mode's density "
            "stays once resolved.",
        ),
        setup=dict(**DEFAULT, machine_hz=2.144, machine_force=1.0, block=8192),
        predict=True,
    )


def _acquisition_spec(rng: np.random.Generator) -> Question:
    n, c = int(pick(rng, (2, 3, 4))), pick(rng, (1.0, 2.0))  # (lighter needs blocks past the longest)
    averages = int(pick(rng, (15, 31)))
    chain = _uniform(n, c)
    result = modal_analysis(
        ChainSystem(np.array(chain["masses"]), np.array(chain["springs"]), np.array(chain["dampers"]))
    )
    slow = min(result.modes, key=lambda m: m.fn_hz)
    fs = sample_rate(result)
    width = 2 * slow.zeta_modal * slow.fn_hz
    block = min(b for b in BLOCKS if fs / b <= width / 4)
    need = max(1000 / slow.fn_hz, (averages + 1) * (block // 2) / fs)
    need = math.ceil(need)
    while _welch_blocks(round(need * fs), block) < averages:
        need += 1
    longest = 10 * math.ceil(1.3 * need / 10)

    def goal(t: OmaState):
        result = modal_analysis(t.system())
        rate = sample_rate(result)
        first = min(result.modes, key=lambda m: m.fn_hz) if result.modes else None
        f1 = first.fn_hz if first else math.nan
        lines = 2 * first.zeta_modal * f1 * t.block / rate if first else math.nan
        return (
            Requirement(f"{n} masses", f"{len(t.masses)}", len(t.masses) == n),
            *(
                kept(what, now[i] if len(now) > i else math.nan, given[i], unit)
                for what, now, given, unit in (
                    ("m", t.masses, chain["masses"], "kg"),
                    ("k", t.springs, chain["springs"], "N/m"),
                    ("c", t.dampers, chain["dampers"], "N·s/m"),
                )
                for i in range(n)
            ),
            at_least("Lines across mode 1's half-power width", lines, 4),
            at_least("Periods of mode 1 recorded", t.duration * f1, 1000),
            at_least("Welch's averages", _welch_blocks(round(t.duration * rate), t.block), averages),
            at_most("The record's length", t.duration, longest, "s"),
        )

    return Question(
        f"The uniform chain of {n} masses (1 kg, 400 N/m, {sig(c, 6)} N·s/m each): its first mode is at "
        f"{number(slow.fn_hz)} Hz with ζ = {number(100 * slow.zeta_modal)} %, sampled at {sig(fs, 6)} Hz. Choose the "
        f"block and the record's length so that four or more lines fall across that mode's half-power width, the "
        f"record holds a thousand of its periods and {averages} or more Welch blocks, in no more than {sig(longest, 6)} s.",
        0,
        f"The half-power width is 2ζf₁ = {number(width)} Hz, so the lines must be {number(width / 4)} Hz apart or "
        f"closer: a block of {number(4 * fs / width)} samples or more, {block} the shortest on offer. Half "
        f"overlapping, {averages} blocks need ({averages} + 1) × {block // 2} samples, "
        f"{number((averages + 1) * (block // 2) / fs)} s, and a thousand periods {number(1000 / slow.fn_hz)} s: "
        f"{need} s does both. A longer block needs twice the record.",
        setup=dict(**chain, duration=float(longest), block=BLOCKS[0]),
        goal=goal,
        design=dict(**chain, duration=float(need), block=block),
    )


PROBLEMS = tuple(
    Problem(key, title, "oma_page", f"See {page_link('oma_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("line-spacing", "FDD's lines", "fdd", "Frequency domain decomposition", _line_spacing),
        ("blocks", "Welch's averages", "fdd", "Frequency domain decomposition", _blocks),
        ("record-length", "How long a record", "limits", "What OMA can't do", _record_length),
        ("line-error", "A frequency to the line", "fdd", "Frequency domain decomposition", _line_error),
        ("efdd-damping", "Damping from the bell", "fdd", "Frequency domain decomposition", _efdd_damping),
        ("kurtosis", "A sine in the noise", "harmonics", "Harmonics", _kurtosis),
        ("node", "Predict: forces at a node", "oma", "Operational modal analysis", _node),
        ("short-blocks", "Predict: short blocks", "limits", "What OMA can't do", _short_blocks),
        ("machine", "Predict: a machine running", "harmonics", "Harmonics", _machine),
        ("harmonic-block", "Predict: a longer block", "harmonics", "Harmonics", _harmonic_block),
        ("acquisition-spec", "Spec: a record and a block", "limits", "What OMA can't do", _acquisition_spec),
    )
)

NOTES_HTML = load_notes("oma", figures=oma_figures.FIGURES, trials=trials_html(TRIALS))
