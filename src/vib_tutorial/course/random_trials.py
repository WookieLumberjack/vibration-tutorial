"""Random vibration's trials, practice problems, tips and notes (#478 Phase 4): Qt-free, so they gather and export
without the page (`links.NOTES_MODULES`).

A trial is a `RandomState`: what it leaves None the page works out from the chain it follows
(`view_models.random_vibration.resolve`). Each is a setup to go back to, started as a long-shaken chain would be;
the ones about estimates run fast, the speed theirs. A problem's numbers are printed round and its answer worked
from them as printed; its `setup` is a state's fields, a chain among them where it needs its own.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.modal import modal_analysis
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick
from ..core.random_vibration import BLOCKS, Input, Quantity
from ..view_models.live_random import KEEP, STEPS_A_PERIOD
from ..view_models.random_vibration import TAB_MILES, TAB_PSD, TAB_STATISTICS, RandomState, _nice
from ..view_models.text import number as sig
from . import random_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TWO_PI = 2.0 * math.pi

TIPS = {
    "kind": "<p><b>Force on one mass</b> or <b>on every mass</b> (independent forces, each with the PSD), or the "
    "<b>base's acceleration</b>, as a shaker table or a vehicle's floor drives it: the base moves, and the chain "
    "with it.</p>",
    "level": "<p>The input's power spectral density across its band: its mean square per hertz. A force's in "
    "N²/Hz, the base's in g²/Hz, as test specifications give it. Its RMS is about √(level × bandwidth).</p>",
    "band": "<p>The band the input covers, its edges falling 48 dB an octave outside it. A shaken base's starts "
    "above 0 Hz: a table can't hold a steady acceleration, and its base would wander off.</p>",
    "mass": "<p>The mass the force acts on.</p>",
    "quantity": "<p>The response watched: a mass's displacement (relative to the base), its acceleration "
    "(absolute, in g), or a spring's force (spring 1 ties m1 to the base). Changing it starts the counting "
    "again; the chain carries on.</p>",
    "index": "<p>Which mass, or which spring.</p>",
    "block": "<p>Welch's block: its length sets the lines' spacing, f<sub>s</sub>/block. Long blocks resolve the "
    "peaks but take long to fill; short ones average more in the same time. Changing it empties the average.</p>",
    "element": "<p>The element whose mass, spring and damper the boxes show. Click a mass, spring or damper on the "
    "chain to pick it, or drag its handle there: the chain carries on from where it is.</p>",
    "element_m": "<p>The picked mass, changed as the chain runs: a heavier one keeps its momentum.</p>",
    "element_k": "<p>The picked spring (spring 1 to the base), changed as the chain runs: its stretch is kept.</p>",
    "element_c": "<p>The picked damper, changed as the chain runs.</p>",
    "stretch": "<p>How long a stretch to ask the largest value of: each whole stretch's largest is kept, and their "
    "mean compared with Davenport's and Vanmarcke's expected largest peak.</p>",
}
CHAIN_TIP = (
    "<p>The chain, shaken as it runs (magnified: the bar underneath is to scale). The base moves with a base input; "
    "a force's arrow shows it as it acts.</p><p><b>Change it as it runs:</b> drag the handle on a mass (heavier "
    "up), on a spring (stiffer up) or on a damper (more damping up). The motion carries on from where it is, and "
    "the counting starts again: it's another chain now.</p>"
)
TIME_TIP = "<p>The response as it runs, with ±1σ and ±3σ of the exact RMS. A dashed line marks a change.</p>"
RMS_TIP = (
    "<p>The RMS so far, against the exact one from H G Hᴴ: it settles toward it, inside the band a record that "
    "long is expected to scatter by, 1/(2√(BT)) (B the response's bandwidth, T the time counted).</p>"
)
INPUT_TIP = "<p>The input's PSD: flat across its band, its edges dragged on the plot below.</p>"
PSD_TIP = (
    "<p>The response's power spectral density: exact, G<sub>y</sub> = H G<sub>u</sub> H<sup>H</sup>, and Welch's "
    "estimate from the run so far, a block added each time one fills. Each mode is a peak; the dotted lines mark "
    "them. Drag the band's edges here.</p>"
)
CUMULATIVE_TIP = (
    "<p>The RMS up to f, √∫<sub>0</sub><sup>f</sup> G df: each mode a step, its height its share. Exact and "
    "estimated, beside Miles' estimate (the modes together) and the run's own RMS.</p>"
)
AMPLITUDE_TIP = (
    "<p>How the response's values fall, over σ (the exact RMS), against the Gaussian: a linear system's response "
    "to a Gaussian input is Gaussian.</p>"
)
PEAKS_TIP = (
    "<p>The heights of the response's peaks (its local maxima), over σ, against Rice's distribution for its "
    "irregularity α = ν₀/ν<sub>p</sub>: Rayleigh for a narrow band (α = 1: one peak a cycle, all above zero), "
    "toward Gaussian for a broad one (many small wiggles, some below zero).</p>"
)

BAND_TIP = (
    "<p>An edge of the input's band. Drag it to narrow or widen the band: the boxes follow, and the counting "
    "starts again. Drag the top past the modes to see the mass line, or in round one mode to see Miles' equation "
    "overestimate.</p>"
)
MILES_TIP = (
    "<p>Each mode in the band as a single-degree-of-freedom system under the input at its frequency: its Q = 1/2ζ, "
    "and the RMS Miles' equation gives it. Their SRSS is the Miles estimate.</p>"
)


def _trial(name: str, note: str, **changes) -> RandomState:
    return RandomState(name, note, **changes)


TRIALS = (
    _trial(
        "Base shake",
        "The base shaken flat at 0.01 g²/Hz across the chain's modes, the last mass's acceleration: watch the RMS "
        "settle toward the exact one, and the estimate's peaks rise out of the scatter, one per mode. <then>On the Miles "
        "tab, Miles' equation, mode by mode, is within a few percent of the exact RMS.",
    ),
    _trial(
        "Force on the last mass",
        "A random force on the last mass, its own acceleration: above the modes the estimate stays up, the force "
        "over the mass, <m>F/m</m> (the mass line), not a resonance, and Miles' equation misses it: the wider the band, the "
        "more.",
        kind=Input.FORCE_ONE,
        tab=TAB_MILES,
        predict=Prediction(
            "A random force on the last mass, its own acceleration measured. Does Miles' equation, mode by mode, get "
            "its RMS right?",
            (
                "Yes, within a few percent",
                "No: it misses what the force does above the modes",
                "It overestimates, counting the peaks twice",
            ),
            1,
            why=(
                "Miles' equation counts each mode's peak. Pushed and measured at the same mass, the acceleration "
                "above the modes is <m>F/m</m>, the mass line, which no peak includes.",
                "",
                "Each peak is counted once. What it leaves out is the mass line above the modes, so it comes out low.",
            ),
        ),
    ),
    _trial(
        "Forces on every mass",
        "Independent forces on every mass (wind, say), the last mass's displacement: <then>mode 1, the most flexible, is "
        "almost all of it. The cumulative RMS steps up once, at mode 1.",
        kind=Input.FORCE_ALL,
        quantity=Quantity.DISPLACEMENT,
    ),
    _trial(
        "The base spring's force",
        "Spring 1, which carries the whole chain off the base: the force a fatigue check would need. <then>Its RMS is "
        "almost all mode 1.",
        quantity=Quantity.SPRING,
        index=0,
    ),
    _trial(
        "Coarse lines",
        "Blocks a sixteenth as long, at 20 times the speed: the lines are coarser than mode 1's peak, which comes "
        "out low and wide (the window smears it). The RMS, the area, is still right.",
        block_scale=1 / 16,
        speed=20.0,
        predict=Prediction(
            "Welch's blocks cut to a sixteenth, so the lines are coarser than mode 1's peak. What happens to the "
            "estimated peak, and to the RMS?",
            (
                "Neither changes",
                "The peak comes out high, the RMS low",
                "Both come out low",
                "The peak comes out low; the RMS is still right",
            ),
            3,
            why=(
                "Lines coarser than the peak can't resolve it: the window smears it, low and wide.",
                "Smearing lowers and widens a peak; it doesn't raise it. And it keeps the area, so the RMS holds.",
                "Smearing spreads the peak's area over its neighbors but keeps it: the RMS, the area's root, holds.",
                "",
            ),
        ),
    ),
    _trial(
        "Narrow band on mode 2",
        "Only ±10 % round mode 2: one peak, its skirts cut off. Miles' equation, which counts the whole of a mode's "
        "peak, now overestimates.",
        band=(0.9, 1.1),
        tab=TAB_MILES,
        predict=Prediction(
            "Only ±10 % round mode 2 is shaken: one peak, its skirts cut off. How does Miles' equation's RMS compare "
            "with the exact one?",
            ("About right", "Too low", "Too high"),
            2,
            why=(
                "Miles' equation assumes a flat input across the whole peak, skirts and all. Cut to ±10 %, the "
                "skirts get little, so it counts response that isn't there.",
                "It counts the whole peak, skirts included, but the input reaches only its middle: it errs high.",
                "",
            ),
        ),
    ),
    _trial(
        "One mode: Rayleigh peaks",
        "The base shaken only round mode 1, the last mass's displacement: one mode, a narrow band. <then>On the "
        "Statistics tab, <m>α<sub>i</sub></m> comes near 1, one peak a cycle, and the peaks' heights fill in Rayleigh's distribution, "
        "none below zero.",
        band=(0.15, 0.55),
        quantity=Quantity.DISPLACEMENT,
        tab=TAB_STATISTICS,
        speed=20.0,
    ),
    _trial(
        "The largest peak",
        "Ten-minute stretches, at 100 times the speed: each one's largest value, against Davenport's and "
        "Vanmarcke's. Then try ten seconds: a stretch sixty times shorter loses only about a third of its largest "
        "peak. <m>3σ</m> isn't a maximum.",
        stretch=600.0,
        speed=100.0,
        tab=TAB_STATISTICS,
        predict=Prediction(
            "Each stretch's largest value is averaged. With stretches of ten minutes instead of ten seconds, sixty "
            "times as long, what happens to it?",
            ("It grows a little", "It stays the same", "It grows about √60 times", "It grows sixty times"),
            0,
            why=(
                "",
                "A longer stretch has more cycles, and more chances of a rare large value: it grows, as <m>√(2 ln ν<sub>0</sub>T)</m>.",
                "The largest value grows only as <m>√(2 ln ν<sub>0</sub>T)</m>: sixty times the time, about a third more.",
                "<m>σ</m> doesn't change with the stretch, only the chance of a rare peak, which grows slowly.",
            ),
        ),
    ),
)

# The page opens on its first trial's settings, at rest.
OPENING = RandomState("", "")


# ------------------------------------------------------------------ practice problems
def _one_mass(fn: float, zeta: float, m: float = 1.0) -> dict:
    """A single mass with natural frequency fn and damping ratio ζ, as a setup's chain."""
    k = m * (TWO_PI * fn) ** 2
    return dict(masses=(m,), springs=(k,), dampers=(2 * zeta * math.sqrt(k * m),))


def _grms(rng: np.random.Generator) -> Question:
    level = pick(rng, (0.001, 0.004, 0.01, 0.04, 0.1))
    lo, hi = pick(rng, (10, 20, 50)), pick(rng, (500, 1000, 2000))
    g = math.sqrt(level * (hi - lo))
    return Question(
        f"A random shaker test is flat at {sig(level, 6)} g²/Hz from {sig(lo, 6)} to {sig(hi, 6)} Hz. What is its "
        "RMS acceleration?",
        g,
        f"The mean square is the area under the PSD: {sig(level, 6)} × ({sig(hi, 6)} − {sig(lo, 6)}) = "
        f"{number(g * g)} g², so the RMS is √{number(g * g)} = {number(g)} g (Grms).",
        unit="g",
        setup=dict(level=level, f_lo=float(lo), f_hi=float(hi)),
    )


def _miles_base(rng: np.random.Generator) -> Question:
    fn, Q, level = pick(rng, (5, 10, 20, 50)), pick(rng, (5, 10, 20, 25)), pick(rng, (0.001, 0.01, 0.04))
    a = math.sqrt(0.5 * math.pi * fn * Q * level)
    return Question(
        f"A single mass on a spring, its natural frequency {sig(fn, 6)} Hz and Q = {sig(Q, 6)}, sits on a base "
        f"shaken flat at {sig(level, 6)} g²/Hz across its resonance. What RMS acceleration does Miles' equation "
        "give it?",
        a,
        f"a<sub>RMS</sub> = √((π/2) f<sub>n</sub> Q G) = √(1.571 × {sig(fn, 6)} × {sig(Q, 6)} × {sig(level, 6)}) = "
        f"{number(a)} g.",
        unit="g",
        setup=dict(**_one_mass(fn, 0.5 / Q), level=level, f_hi=float(_nice(3 * fn)), tab=TAB_MILES),
    )


def _miles_force(rng: np.random.Generator) -> Question:
    m, k = pick(rng, (1, 2, 5)), pick(rng, (1000, 4000, 10000))
    zeta, level = pick(rng, (0.01, 0.02, 0.05)), pick(rng, (0.1, 1, 10))
    fn = math.sqrt(k / m) / TWO_PI
    x = math.sqrt(math.pi * fn * level / (4 * zeta)) / k
    c = 2 * zeta * math.sqrt(k * m)
    return Question(
        f"A {sig(m, 6)} kg mass on a {sig(k, 6)} N/m spring, ζ = {sig(zeta, 6)}, takes a random force flat at "
        f"{sig(level, 6)} N²/Hz across its resonance. What is the RMS of its displacement, by Miles' equation?",
        1000 * x,
        f"f<sub>n</sub> = √(k/m)/2π = {number(fn)} Hz. The resonant part of the force's mean square is "
        f"(π/2) f<sub>n</sub> Q G = (π/4ζ) f<sub>n</sub> G = {number(math.pi * fn * level / (4 * zeta))} N², and the "
        f"spring turns its RMS into displacement: x<sub>RMS</sub> = √({number(math.pi * fn * level / (4 * zeta))})/k "
        f"= {number(1000 * x)} mm.",
        unit="mm",
        setup=dict(
            masses=(m,),
            springs=(k,),
            dampers=(c,),
            kind=Input.FORCE_ONE,
            level=level,
            f_hi=float(_nice(3 * fn)),
            quantity=Quantity.DISPLACEMENT,
            tab=TAB_MILES,
        ),
    )


def _crossings(rng: np.random.Generator) -> Question:
    nu0, k = pick(rng, (5, 10, 20, 50)), pick(rng, (2, 3, 4))
    rate = 60 * nu0 * math.exp(-0.5 * k * k)
    return Question(
        f"A Gaussian response crosses zero upward {sig(nu0, 6)} times a second. How many times a minute, on "
        f"average, does it cross {sig(k, 6)}σ upward?",
        rate,
        f"Rice: ν<sub>a</sub> = ν₀ e<sup>−a²/2σ²</sup> = {sig(nu0, 6)} × e<sup>−{sig(k * k / 2, 6)}</sup> = "
        f"{number(rate / 60)} a second, {number(rate)} a minute.",
        unit="per minute",
        tolerance=0.02,
    )


def _davenport(rng: np.random.Generator) -> Question:
    fn, minutes = pick(rng, (10, 20, 50, 100)), pick(rng, (1, 10, 60))
    cycles = fn * 60 * minutes
    r = math.sqrt(2 * math.log(cycles))
    factor = r + 0.5772 / r
    return Question(
        f"A narrow-band response at {sig(fn, 6)} Hz runs for {sig(minutes, 6)} min. By Davenport, what is its "
        "expected largest peak, in multiples of σ?",
        factor,
        f"ν₀T = {sig(fn, 6)} × {sig(60 * minutes, 6)} s = {number(cycles)} cycles; √(2 ln ν₀T) = {number(r)}, and the "
        f"expected largest peak is that + 0.577/{number(r)} = {number(factor)}σ: well past 3σ.",
        unit="σ",
        tolerance=0.01,
        setup=dict(tab=TAB_STATISTICS),
    )


def _lines(rng: np.random.Generator) -> Question:
    fn, zeta = pick(rng, (2, 5, 10, 20)), pick(rng, (0.005, 0.01, 0.02, 0.05))
    fs, block = pick(rng, (100, 200, 500, 1000)), int(pick(rng, (1024, 2048, 4096, 8192)))
    width = 2 * zeta * fn
    lines = width * block / fs
    return Question(
        f"A mode at {sig(fn, 6)} Hz with ζ = {sig(zeta, 6)}, estimated by Welch's method from a record sampled at "
        f"{sig(fs, 6)} Hz in blocks of {block}. How many lines fall across its half-power width?",
        lines,
        f"The lines are f<sub>s</sub>/block = {number(fs / block)} Hz apart; the half-power width is 2ζf<sub>n</sub> "
        f"= {number(width)} Hz: {number(lines)} lines. Four or more resolve the peak.",
        unit="lines",
        tolerance=0.02,
    )


def _double_damping(rng: np.random.Generator) -> Question:
    return Question(
        "A lightly damped mass on a shaken base: its damping is doubled. What happens to its RMS acceleration?",
        0,
        "It falls by √2, to 71 %: Miles' a<sub>RMS</sub> = √((π/2) f<sub>n</sub> Q G) goes as √Q. The peak halves, "
        "but it's twice as wide.",
        choices=("It falls to about 71 %", "It halves", "It falls to a quarter", "It stays the same"),
        why=(
            "",
            "The peak halves, but it's twice as wide: the area, the mean square, halves, so the RMS falls by √2.",
            "Miles' mean square goes as Q and the RMS as √Q: half the Q is 1/√2 of the RMS, not a quarter.",
            "A broadband input feeds the resonance, whose area goes as Q: less Q, less response.",
        ),
        setup=dict(**_one_mass(10.0, 0.04), f_hi=50.0, tab=TAB_MILES),
        predict=True,
    )


def _longer_record(rng: np.random.Generator) -> Question:
    return Question(
        "A random response is recorded ten times as long. What happens to the largest peak you expect in it?",
        0,
        "It grows a little: the largest peak goes as about √(2 ln ν₀T), so ten times the time adds only 10–20 % "
        "(3.2σ over a hundred cycles, 3.9σ over a thousand).",
        choices=("It grows a little", "It stays the same", "It grows about √10 times", "It grows ten times"),
        why=(
            "",
            "A longer record has more cycles, and more chances of a rare large peak: it grows, as √(2 ln ν₀T).",
            "The largest peak grows only as √(2 ln ν₀T): 10–20 % for ten times the time.",
            "The response's σ doesn't change with the record's length, only the chance of a rare peak, which grows "
            "slowly, as √(2 ln ν₀T).",
        ),
        setup=dict(tab=TAB_STATISTICS),
        predict=True,
    )


def _coarse_lines(rng: np.random.Generator) -> Question:
    return Question(
        "Welch's block is cut to a sixteenth, so the lines are coarser than a mode's peak. What happens to the "
        "estimated peak and the RMS?",
        0,
        "The peak comes out low and wide, smeared by the window over the coarse lines; the RMS, the area, is still "
        "right.",
        choices=(
            "The peak comes out low; the RMS is still right",
            "Both come out low",
            "The peak comes out high; the RMS low",
            "Neither changes",
        ),
        why=(
            "",
            "Coarse lines smear the peak sideways, but the area under the PSD, the mean square, is kept: only the "
            "peak's height suffers.",
            "Smearing over wide lines can only spread the peak out, lowering it; the area, and so the RMS, stays.",
            "A line wider than the peak can't show its height: the window spreads it, and it comes out low and wide.",
        ),
        setup=dict(**_one_mass(5.0, 0.01), f_hi=20.0, block=256, speed=20.0),
        predict=True,
    )


def _mass_line(rng: np.random.Generator) -> Question:
    return Question(
        "A random force on a single mass, ζ = 0.1, its acceleration: the force's band is widened from 2 to 20 times "
        "the natural frequency, the level kept. What happens to the RMS acceleration?",
        0,
        "It nearly doubles, 0.66 g to 1.19 g: far above resonance the mass's acceleration is the force over the mass "
        "(the mass line), flat, so every hertz of the band adds to it. Miles' equation, which only sees the peak, "
        "stays at 0.64 g.",
        choices=("It grows a lot", "It hardly changes: the resonance dominates", "It falls"),
        why=(
            "",
            "That's Miles' view, which sees only the peak. Above resonance a mass's acceleration is F/m, flat, so "
            "every hertz the band adds adds to it.",
            "A wider band at the same level adds force, and above resonance all of it shows in the acceleration "
            "(F/m): it can only grow.",
        ),
        setup=dict(**_one_mass(5.0, 0.1), kind=Input.FORCE_ONE, level=1.0, f_hi=100.0, block=256, tab=TAB_MILES),
        predict=True,
    )


def _welch_spec(rng: np.random.Generator) -> Question:
    fn, zeta = pick(rng, (2, 5, 10)), pick(rng, (0.01, 0.02, 0.05))
    chain = _one_mass(fn, zeta)
    hi = 5 * fn
    fs = 1.0 / (KEEP / (STEPS_A_PERIOD * hi))
    shortest = min(b for b in BLOCKS if b >= 4 * fs / (2 * zeta * fn))

    def goal(t: RandomState):
        assert t.f_hi is not None and t.block is not None, "the page's state has them all"
        rate = 1.0 / (KEEP / (STEPS_A_PERIOD * t.f_hi))
        system = t.chain()
        modes = modal_analysis(system).modes if system is not None else []
        width = 2 * modes[0].zeta_modal * modes[0].fn_hz if modes else math.nan
        return (
            Requirement("One mass", f"{len(t.masses)}", len(t.masses) == 1),
            *(
                kept(what, now[0] if now else math.nan, given[0], unit)
                for what, now, given, unit in (
                    ("Its mass", t.masses, chain["masses"], "kg"),
                    ("Its spring", t.springs, chain["springs"], "N/m"),
                    ("Its damper", t.dampers, chain["dampers"], "N·s/m"),
                )
            ),
            kept("The band's top", t.f_hi, hi, "Hz"),
            at_least("Lines across the half-power width", width * t.block / rate, 4),
            at_most("Welch's block", t.block, shortest, "samples"),
        )

    return Question(
        f"A single mass, f<sub>n</sub> = {sig(fn, 6)} Hz and ζ = {sig(zeta, 6)}, on a base shaken to {sig(hi, 6)} Hz "
        f"(sampled at {number(fs)} Hz). Choose Welch's block so that four or more lines fall across the mode's "
        "half-power width, and no longer than that needs: each block takes its own length to fill.",
        0,
        f"The half-power width is 2ζf<sub>n</sub> = {number(2 * zeta * fn)} Hz, so the lines must be "
        f"{number(zeta * fn / 2)} Hz apart or closer: a block of {number(4 * fs / (2 * zeta * fn))} samples or more, "
        f"{shortest} the shortest on offer, {number(shortest / fs)} s of the run. Twice that would average half as "
        "many blocks in the same time.",
        setup=dict(**chain, f_hi=float(hi), block=BLOCKS[0], tab=TAB_PSD),
        goal=goal,
        design=dict(**chain, f_hi=float(hi), block=shortest, tab=TAB_PSD),
    )


PROBLEMS = tuple(
    Problem(key, title, "random_page", f"See {page_link('random_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("grms", "A test's Grms", "psd", "Random vibration", _grms),
        ("miles-base", "Miles' equation", "miles", "Miles' equation", _miles_base),
        ("miles-force", "Miles' equation for a force", "miles", "Miles' equation", _miles_force),
        ("crossings", "Crossing a level", "statistics", "How often, how high", _crossings),
        ("davenport", "The largest peak", "statistics", "How often, how high", _davenport),
        ("lines", "Lines across a peak", "welch", "Estimating it from a record", _lines),
        ("double-damping", "Predict: twice the damping", "miles", "Miles' equation", _double_damping),
        ("longer-record", "Predict: a longer record", "statistics", "How often, how high", _longer_record),
        ("coarse-lines", "Predict: coarse lines", "welch", "Estimating it from a record", _coarse_lines),
        ("mass-line", "Predict: a wider band", "miles", "Miles' equation", _mass_line),
        ("welch-spec", "Spec: a block", "welch", "Estimating it from a record", _welch_spec),
    )
)

NOTES_HTML = load_notes("random_vibration", figures=random_figures.FIGURES, trials=trials_html(TRIALS))

__all__ = ["NOTES_HTML", "PROBLEMS", "TIPS", "TRIALS"]
