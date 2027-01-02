"""Signals & spectra's Things to try, practice problems, tips and notes (#478 item 7).

The page's state is `view_models/signals.py`'s `SignalsState`; the app's page (`native/app/src/signals_page.rs`) binds
its controls to the Rust mirror of it and runs it live. A trial is a setup to go back to: the body, its accelerometer,
the force and the acquisition, then the run from rest (`start=RUN`) or the tones' steady state (`start=SETTLED`), so its
first block holds no start. Its prediction is asked only once the reader has handled the system (the app's `TrialBox`,
`native/app/src/trials.rs`), about a case they haven't tried. One channel throughout: the two channels' ratio (an FRF,
coherence) is the Virtual modal test's, later.

Working on it: `tests/numbers/test_numbers_signals.py` checks the trials' numbers on the live run, `tests/test_practice.py`
the problems.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, number, pick, rounded
from ..core.signals import (
    FILTER_RATIO,
    WINDOWS,
    Window,
    apparent,
    blocks_needed,
    mass_loaded,
    usable_band,
    window_props,
)
from ..view_models.live_signals import Channel, Drive
from ..view_models.signals import BLOCKS, TAB_SENSORS, TAB_SPECTROGRAM, Scale, SignalsState, Start
from ..view_models.text import fixed
from ..view_models.text import number as sig
from . import signals_figures
from .links import load_notes, page_link
from .trials_text import trials_html

STRUCK: dict[str, Any] = (
    dict(  # a 1 kg body at 50 Hz with ζ = 0.01, struck as each block starts, no window, one blow a block
        stiffness=98_696.0,
        damping=6.283,
        drive=Drive.NONE,
        auto_hit=True,
        overlap=0.0,
        window=Window.RECTANGULAR,
        block=4096,
        start=Start.RUN,
    )
)

TRIALS = (
    SignalsState(
        "A tone between lines",
        "The tones moved to 50.5 Hz and 70 Hz, the second only a thousandth of a newton, and no window "
        "(Rectangular). A tone on a line reads its truth exactly, the circle; 50.5 Hz is half-way between two "
        "lines, and reads 0.64 of its truth (−3.9 dB, the rectangular window's scalloping loss). The rest leaks "
        "across every line, falling only as 1/<m>f</m>: at 70 Hz the leak reads 19 times the 0.0012 m/s² tone "
        "that's there.",
        f1=50.5,
        f2=70.0,
        force2=0.001,
        window=Window.RECTANGULAR,
        start=Start.SETTLED,
        predict=Prediction(
            "The tone moved to 50.5 Hz, half-way between two lines, with no window. What does the spectrum show?",
            (
                "Its true amplitude, on one line",
                "A lower reading, and energy leaking across every line",
                "Two lines reading half each",
            ),
            1,
            why=(
                "Only a tone exactly on a line falls on it. Half-way between, the nearest lines read 0.64 of it, "
                "and the rest leaks across the spectrum.",
                "",
                "The amplitude doesn't share out evenly: each neighboring line reads 0.64 of it (scalloping), and "
                "the rest leaks across every line.",
            ),
        ),
    ),
    SignalsState(
        "Windows",
        "The same tones through a Hann window. <then>The 50.5 Hz tone reads 0.85 of its truth (−1.4 dB) and spreads "
        "over a few lines, but its skirts fall as 1/<m>f</m>³: the small tone at 70 Hz stands clear, read at 0.99 "
        "of its truth. Pick Flat top: the 50.5 Hz tone reads 0.999 of its truth, wherever it falls; the price is "
        "a main lobe 5 lines wide each side. The Windows tab sets them side by side.",
        f1=50.5,
        f2=70.0,
        force2=0.001,
        window=Window.HANN,
        start=Start.SETTLED,
    ),
    SignalsState(
        "Aliasing",
        "A 900 Hz tone sampled at 1024 Hz with the anti-alias filter off. It's above Nyquist (512 Hz), so it folds "
        "back to 1024 − 900 = 124 Hz at its whole amplitude, 0.99 m/s², and can't be told from a real 124 Hz tone. "
        "The close-up shows why: the dots trace a slow sine through the fast one (so does the mass on screen, "
        "drawn 60 times a second). Tick the anti-alias filter: an 8-pole low-pass at "
        "<m>f<sub>s</sub></m>/2.56 = 400 Hz cuts it to 0.0015 of itself (−56 dB) before the sampler sees it.",
        f1=900.0,
        force2=0.0,
        filtered=False,
        zoom=True,
        start=Start.SETTLED,
        predict=Prediction(
            "A 900 Hz tone sampled at 1024 Hz with the anti-alias filter off. Where does it show?",
            ("Nowhere: it's above Nyquist", "At 900 Hz", "At 124 Hz, at its full amplitude"),
            2,
            why=(
                "Sampling doesn't drop what's above Nyquist, it folds it back. Removing it is the anti-alias "
                "filter's job.",
                "Sampled at 1024 Hz, nothing above 512 Hz shows where it is: it folds back to 1024 − 900 = 124 Hz.",
                "",
            ),
        ),
    ),
    SignalsState(
        "A tone in noise",
        "A 100 Hz tone of 0.054 m/s² (a 0.05 N force) in measurement noise of RMS 0.5 m/s², ten times bigger. "
        "Each line holds the noise in a band about <m>Δf</m> wide: in blocks of 4096 its level, dashed, is 0.019, "
        "and the tone stands 2.8 times above it. The level falls as <m>1/√N</m>: in blocks of 256 it's 0.077, "
        "and the tone drowns.",
        f1=100.0,
        force1=0.05,
        force2=0.0,
        noise=0.5,
        block=4096,
        averages=8,
        start=Start.SETTLED,
        predict=Prediction(
            "A tone in noise, read as an amplitude spectrum: the block made 4 times longer (the same sample rate). "
            "What happens to the tone's line, and to the noise around it?",
            (
                "Both halve",
                "The tone grows 4 times; the noise stays",
                "Both stay the same",
                "The tone stays; the noise halves",
            ),
            3,
            why=(
                "The tone's power sits in one line however fine the lines are, so its amplitude stays; only the "
                "noise per line falls.",
                "A peak amplitude spectrum reads a tone at its amplitude whatever the block; it's the noise per "
                "line that falls, by √4.",
                "Each line now holds the noise of a band a quarter as wide, so the noise in it falls by √4; the "
                "tone, all in one line, keeps its amplitude.",
                "",
            ),
        ),
    ),
    SignalsState(
        "Noise, averaged",
        "A random force of RMS 1 N jiggles the body. Dashed is the truth: the force's flat density through the "
        "body's <m>|A|</m>², peaked at its 30 Hz mode. One block of 256 scatters about it by 100 %; as the "
        "averages count up to 64 the scatter falls to an eighth (<m>1/√n<sub>d</sub></m>), but the level stays: "
        "averaging makes it certain, not lower. With lines 4 Hz apart the mode's peak, 1.2 Hz wide, is cut short: "
        "a longer block resolves it.",
        drive=Drive.NOISE,
        block=256,
        averages=64,
        scale=Scale.PSD,
        start=Start.RUN,
        predict=Prediction(
            "Noise, its PSD averaged over 64 blocks instead of one. What happens to it?",
            (
                "The level stays; the scatter falls to an eighth",
                "The level falls to an eighth",
                "The level falls to 1/64",
                "Nothing changes",
            ),
            0,
            why=(
                "",
                "Every block has the same noise level, so their average does too. It's the scatter that falls, as "
                "1/√64.",
                "Averaging blocks doesn't lower the noise: each has the same level, and so does their mean. Only "
                "the scatter falls, as 1/√64.",
                "The level stays, but averaging 64 blocks shrinks each line's scatter to 1/√64, an eighth.",
            ),
        ),
    ),
    SignalsState(
        "A struck mode",
        "The hammer strikes as each block starts (a triggered measurement), on a 50 Hz body with "
        "<m>ζ</m> = 0.01: 49.75 Hz with the accelerometer's 10 g on it. <then>Its half-power width, "
        "<m>2ζf<sub>n</sub></m> = 1 Hz, has four lines across it in a 4 s block (<m>Δf</m> = 0.25 Hz), and the "
        "peak meets the dashed truth. Halve the block, and again: with <m>Δf</m> = 1 Hz the peak is a line or two "
        "wide and reads low. No window here: the ringing dies inside the block, and a Hann window would throw "
        "away its start, where most of it is.",
        **STRUCK,
    ),
    SignalsState(
        "A chirp's spectrogram",
        "A sine swept from 10 to 400 Hz every 4 s, in blocks of 256 (0.25 s) overlapping by 75 %. <then>The averaged "
        "spectrum can't say when each frequency was there; the spectrogram, filling as each block lands, shows "
        "the sweep as a line, brightest as it passes the body's 30 Hz mode. A shorter block places it better in "
        "time and worse in frequency: <m>Δf T</m> = 1.",
        drive=Drive.CHIRP,
        f1=10.0,
        f2=400.0,
        sweep=4.0,
        block=256,
        overlap=75.0,
        averages=64,
        tab=TAB_SPECTROGRAM,
        start=Start.RUN,
    ),
    SignalsState(
        "A heavy accelerometer",
        "The struck mode again, with a 250 g accelerometer: its mass adds to the body's, the stiffness unchanged, "
        "and the peak moves from 49.75 Hz to 44.72 Hz, <m>√(1/1.25)</m> of 50 Hz. Drag its mass on this tab as it "
        "runs and watch the peak follow. A sensor must be light beside what it measures, and it reads true only "
        "well below its own resonance: within 5 % up to 0.22 of it, 6.5 kHz for a 30 kHz accelerometer.",
        **STRUCK,
        sensor_mass=0.25,
        tab=TAB_SENSORS,
        predict=Prediction(
            "The 10 g accelerometer on the 1 kg body ringing at 49.75 Hz is swapped for a 250 g one. Where does "
            "the peak go?",
            ("It stays: a sensor only reads", "Down, to about 45 Hz", "Up, to about 55 Hz"),
            1,
            why=(
                "The sensor moves with the body, so its mass is the body's too: √(k/(m + m<sub>s</sub>)) falls.",
                "",
                "More mass on the same spring rings slower, not faster.",
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _alias(rng: np.random.Generator) -> Question:
    fs = pick(rng, (500, 1000, 1024, 2000, 2048))
    f = rounded(fs * pick(rng, (0.6, 0.7, 0.85, 1.15, 1.3, 1.6, 2.2)), 3)
    shown = apparent(f, fs)
    return Question(
        f"A {number(f)} Hz tone is sampled at {sig(fs, 6)} Hz with no anti-alias filter. At what frequency does it show "
        "in the spectrum?",
        shown,
        f"Nyquist is f<sub>s</sub>/2 = {number(fs / 2)} Hz, below the tone, so it folds back: the samples fit a "
        f"sine at |f − kf<sub>s</sub>| for the k that lands in 0 … f<sub>s</sub>/2, here {number(shown)} Hz.",
        unit="Hz",
        setup=dict(f1=f, force2=0.0, fs=float(fs), filtered=False, window=Window.HANN, start=Start.SETTLED),
    )


def _line_spacing(rng: np.random.Generator) -> Question:
    fs = pick(rng, (512, 1000, 1024, 2048, 4096, 5000))
    n = int(pick(rng, BLOCKS[2:]))
    return Question(
        f"An analyzer takes blocks of {n} samples at {sig(fs, 6)} Hz. How far apart are the spectrum's lines?",
        fs / n,
        f"The block lasts T = N/f<sub>s</sub> = {number(n / fs)} s, and the lines are Δf = 1/T = "
        f"f<sub>s</sub>/N = {number(fs / n)} Hz apart.",
        unit="Hz",
        setup=dict(fs=float(fs), block=n, start=Start.SETTLED),
    )


def _record_length(rng: np.random.Generator) -> Question:
    fs = pick(rng, (1024, 2048, 4096))
    n = int(pick(rng, (1024, 2048, 4096, 8192)))
    averages = int(pick(rng, (4, 8, 10, 20)))
    overlap = pick(rng, (0, 50, 75))
    samples = blocks_needed(n, averages, overlap / 100.0)
    return Question(
        f"{averages} averages of {n}-sample blocks at {sig(fs, 6)} Hz, overlapping by {sig(overlap, 6)} %. How long a "
        "record does that take?",
        samples / fs,
        f"Each new block starts {sig(100 - overlap, 6)} % of a block, {round(n * (1 - overlap / 100))} samples, "
        f"after the last: N + (n − 1) × {round(n * (1 - overlap / 100))} = {samples} samples, "
        f"{number(samples / fs)} s.",
        unit="s",
        setup=dict(
            fs=float(fs),
            block=n,
            averages=averages,
            overlap=float(overlap),
            drive=Drive.NOISE,
            scale=Scale.PSD,
            start=Start.RUN,
        ),
    )


def _scalloping(rng: np.random.Generator) -> Question:
    kind = (Window.RECTANGULAR, Window.HANN)[int(rng.integers(2))]
    a = pick(rng, (1, 2, 5, 10))
    loss = -window_props(kind).scalloping_db  # dB
    reads = a * 10 ** (-loss / 20)
    name = "no window" if kind is Window.RECTANGULAR else f"a {kind.value} window"
    return Question(
        f"A tone of amplitude {sig(a, 6)} lies exactly half-way between two lines. With {name}, what amplitude does "
        "the largest line read?",
        reads,
        f"Half-way between lines is the worst place: the window's spectrum half a line from its center, the "
        f"scalloping loss, is {number(loss)} dB for {name}: {sig(a, 6)} × 10<sup>−{number(loss)}/20</sup> = "
        f"{number(reads)}. (No window: 2/π, 3.92 dB; Hann 1.42 dB; a flat top, almost none: that's what it's for.)",
        setup=dict(f1=50.5, force2=0.0, window=kind, start=Start.SETTLED),
    )


def _accelerometer_band(rng: np.random.Generator) -> Question:
    fn = pick(rng, (10000, 20000, 30000, 50000))
    zeta = 0.01
    r = usable_band(zeta)
    return Question(
        f"A piezoelectric accelerometer resonates at {sig(fn / 1000, 6)} kHz, almost undamped (ζ = 0.01). Up to what "
        "frequency does it read the acceleration within 5 %?",
        r * fn,
        f"It reads 1/|1 − r² + 2iζr| of the truth; with ζ small, 1/(1 − r²) = 1.05 at r = √(1 − 1/1.05) = "
        f"{number(r)}: {number(r * fn)} Hz, about a fifth of its f<sub>n</sub>.",
        unit="Hz",
        setup=dict(sensor_hz=float(fn), sensor_zeta=zeta, tab=TAB_SENSORS),
    )


def _mass_loading(rng: np.random.Generator) -> Question:
    f = pick(rng, (100, 200, 500, 1000))
    m = pick(rng, (0.2, 0.5, 1, 2))
    ms = pick(rng, (0.005, 0.01, 0.03, 0.05))
    shift = f - mass_loaded(f, m, ms)
    return Question(
        f"A {sig(1000 * ms, 6)} g accelerometer is fixed where a {sig(f, 6)} Hz mode's modal mass is {sig(m, 6)} kg. How far "
        "does it lower the mode's frequency?",
        shift,
        f"Its mass adds to the modal mass, the stiffness unchanged: f √(m/(m + m<sub>s</sub>)) = {sig(f, 6)} × "
        f"√({sig(m, 6)}/{number(m + ms)}) = {number(f - shift, 5)} Hz, {number(shift)} Hz lower.",
        unit="Hz",
        tolerance=0.03,
        setup=dict(STRUCK, tab=TAB_SENSORS),
    )


def _faster_sampling(rng: np.random.Generator) -> Question:
    return Question(
        "An analyzer's sample rate is doubled, its block still the same number of samples. What happens to the "
        "spacing between lines?",
        0,
        "It doubles: Δf = f<sub>s</sub>/N, or 1/T with the block now half as long. A higher f<sub>s</sub> reaches "
        "higher frequencies, but only a longer block resolves finer.",
        choices=("It doubles (coarser)", "It halves (finer)", "It stays the same"),
        why=(
            "",
            "A higher f<sub>s</sub> reaches higher frequencies, not finer ones: Δf = f<sub>s</sub>/N doubles, the "
            "block now half as long in time.",
            "Δf = f<sub>s</sub>/N: twice the sample rate over the same N samples is twice the spacing.",
        ),
        setup=dict(fs=2048.0, f2=51.0, force2=0.5, start=Start.SETTLED),
        predict=True,
    )


def _more_averages(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (4, 16)))
    return Question(
        f"A noise PSD is averaged over {n} blocks instead of one. What happens to it?",
        0,
        f"Its level stays (the density doesn't depend on the averaging), but each line's scatter falls to "
        f"1/√{n} of the single block's 100 %.",
        choices=(
            f"The level stays; the scatter falls to 1/√{n}",
            f"The level falls to 1/{n}",
            f"The level falls to 1/√{n}",
            "Nothing changes",
        ),
        why=(
            "",
            "Averaging takes the mean of the blocks' PSDs, which is the same density: only its scatter falls.",
            "That's how the scatter falls; the level, the mean of the blocks' densities, stays.",
            f"The level stays, but each line's scatter falls, to 1/√{n} of a single block's 100 %.",
        ),
        setup=dict(drive=Drive.NOISE, averages=n, scale=Scale.PSD, start=Start.RUN),
        predict=True,
    )


def _longer_block(rng: np.random.Generator) -> Question:
    return Question(
        "A tone sits in white noise, read on a peak amplitude spectrum. The block is made 16 times longer (same "
        "sample rate). What happens to the tone's line and to the noise around it?",
        0,
        "The tone stays at its amplitude; the noise in each line falls to a quarter (√16), since each line now holds "
        "the noise in a band a sixteenth as wide. That is how a tone is dug out of noise.",
        choices=(
            "The tone stays; the noise falls to a quarter",
            "Both stay the same",
            "The tone grows 16 times; the noise stays",
            "Both fall to a quarter",
        ),
        why=(
            "",
            "Each line now holds the noise of a band a sixteenth as wide, so the noise in it falls by √16; the tone, "
            "all in one line, keeps its amplitude.",
            "A peak amplitude spectrum reads a tone at its amplitude whatever the block; it's the noise per line "
            "that falls, by √16.",
            "The tone's power sits in one line however fine the lines are, so its amplitude stays; only the noise "
            "per line falls.",
        ),
        setup=dict(force2=0.0, noise=2.0, block=16384, start=Start.SETTLED),
        predict=True,
    )


def _acquisition_spec(rng: np.random.Generator) -> Question:
    top = pick(rng, (100, 200, 400))
    gap = pick(rng, (0.5, 1, 2))
    averages = int(pick(rng, (4, 8)))
    fs = rounded(1.1 * FILTER_RATIO * top, 2)
    n = next(b for b in BLOCKS if fs / b <= gap / 4)
    longest = rounded(1.2 * blocks_needed(n, averages, 0.5) / fs, 2)

    def goal(t: SignalsState):
        record = blocks_needed(t.block, t.averages, t.overlap / 100.0) / t.fs
        return (
            Requirement("The anti-alias filter on", "on" if t.filtered else "off", t.filtered),
            at_least("The good band, f<sub>s</sub>/2.56", t.fs / FILTER_RATIO, float(top), "Hz"),
            at_most("The lines' spacing Δf", t.fs / t.block, gap / 4, "Hz"),
            at_least("Averages", t.averages, averages),
            at_most("The record", record, longest, "s"),
        )

    return Question(
        f"Two tones {sig(gap, 6)} Hz apart near {sig(top, 6)} Hz are to be measured with an anti-alias filter, at least "
        f"4 lines apart (Δf ≤ {number(gap / 4)} Hz), averaged {averages} times, all from a record no longer than "
        f"{number(longest, 2)} s. Set up the acquisition.",
        0,
        f"The filter keeps f<sub>s</sub>/2.56, so f<sub>s</sub> ≥ 2.56 × {sig(top, 6)} = {number(2.56 * top, 4)} Hz; "
        f"no higher than needed, since Δf = f<sub>s</sub>/N and the block's length T = 1/Δf ≥ {number(4 / gap)} s "
        f"is fixed by the resolution. With f<sub>s</sub> = {number(fs, 2)} Hz, N = {n} gives Δf = "
        f"{number(fs / n)} Hz. {averages} blocks end to end take {number(averages * n / fs)} s, too long; "
        f"overlapping them by 50 % takes {number(blocks_needed(n, averages, 0.5) / fs)} s.",
        setup=dict(f1=float(top - gap), f2=float(top), force2=0.5, filtered=False, start=Start.SETTLED),
        goal=goal,
        design=dict(
            f1=float(top - gap),
            f2=float(top),
            force2=0.5,
            fs=fs,
            block=n,
            averages=averages,
            overlap=50.0,
            start=Start.SETTLED,
        ),
    )


PROBLEMS = tuple(
    Problem(key, title, "signals_page", f"See {page_link('signals_page', anchor, section)}{more}.", make)
    for key, title, anchor, section, more, make in (
        ("alias", "Where an alias shows", "aliasing", "Aliasing", "", _alias),
        ("line-spacing", "Line spacing", "dft-lines", "Blocks and lines", "", _line_spacing),
        (
            "record-length",
            "A record's length",
            "averaging",
            "Averaging",
            ": how far apart do the blocks start?",
            _record_length,
        ),
        ("scalloping", "Between two lines", "leakage", "Leakage", ": the scalloping loss", _scalloping),
        ("accelerometer-band", "An accelerometer's band", "transducers", "Transducers", "", _accelerometer_band),
        ("mass-loading", "Mass loading", "mass-loading", "Mass loading", "", _mass_loading),
        ("faster-sampling", "Predict: a faster sample rate", "dft-lines", "Blocks and lines", "", _faster_sampling),
        ("more-averages", "Predict: more averages", "averaging", "Averaging", "", _more_averages),
        ("longer-block", "Predict: a longer block", "scaling", "Amplitude or density", "", _longer_block),
        (
            "acquisition-spec",
            "Spec: set up an acquisition",
            "dft-lines",
            "Blocks and lines",
            ", the anti-alias filter and averaging",
            _acquisition_spec,
        ),
    )
)

TIPS = {
    "mass": "<p>The body's mass m (the accelerometer's adds to it).</p>",
    "stiffness": "<p>Its spring's stiffness k.</p>",
    "damping": "<p>Its damper's coefficient c.</p>",
    "drive": "<p>The shaker's force on the body. <b>Two tones:</b> two sines. <b>Chirp:</b> a sine swept from "
    "f₁ to f₂, again and again. <b>Random:</b> a broadband force (white well past Nyquist). <b>None:</b> only the "
    "hammer.</p>",
    "f1": "<p>The first tone's frequency (the chirp's start).</p>",
    "force1": "<p>The first tone's force amplitude (the chirp's).</p>",
    "f2": "<p>The second tone's frequency (the chirp's end).</p>",
    "force2": "<p>The second tone's force amplitude.</p>",
    "sweep": "<p>How long each sweep of the chirp takes.</p>",
    "random": "<p>The random force's RMS.</p>",
    "hammer": "<p>The hammer's peak force: a half-sine of this height.</p>",
    "tip": "<p>How long the blow lasts: a hard tip a fraction of a millisecond, a soft one several. Its force's "
    "spectrum is flat to about 1/T and falls past it.</p>",
    "hit": "<p>Strike the body now (or click the mass).</p>",
    "auto_hit": "<p>Strike as each block starts, as a triggered impact test does: every block then holds one blow "
    "and its ringing.</p>",
    "fs": "<p>The sample rate f<sub>s</sub>. Only frequencies up to f<sub>s</sub>/2 (Nyquist) can be represented.</p>",
    "filtered": "<p>An 8-pole Butterworth low-pass at f<sub>s</sub>/2.56 on each channel before the sampler, as "
    "analyzers have, so nothing above Nyquist folds back.</p>",
    "noise": "<p>Measurement noise added at the samples (the acceleration's), by its RMS: a sensor's and an "
    "amplifier's, spread evenly up to Nyquist.</p>",
    "block": "<p>Samples per block N: the block lasts N/f<sub>s</sub> and its lines are f<sub>s</sub>/N apart.</p>",
    "window": "<p>The taper each block is multiplied by before its DFT.</p>",
    "averages": "<p>How many of the latest blocks are averaged (as power). A change keeps the blocks it has.</p>",
    "overlap": "<p>How much each block overlaps the one before.</p>",
    "channel": "<p>The channel analyzed: the accelerometer on the body, or the force on it (the shaker's or the "
    "hammer's).</p>",
    "scale": "<p><b>Peak amplitude:</b> scaled so a tone reads its amplitude. <b>PSD:</b> scaled so noise reads "
    "its density (units²/Hz), whatever the block or the window.</p>",
    "zoom": "<p>Show the last 64 samples close up, to see what the sampler sees, rather than the whole block and "
    "its window.</p>",
    "sensor_mass": "<p>The accelerometer's mass, its case and mounting included: it adds to the body's.</p>",
    "sensor_hz": "<p>The accelerometer's own natural frequency: its seismic mass on its crystal.</p>",
    "sensor_zeta": "<p>Its damping ratio.</p>",
}
TIME_TIP = (
    "<p>The block filling now: the signal the sampler sees (thin; through the filter when it's on), its samples "
    "falling on it (dots), and the window the block will be multiplied by (dashed, scaled to its largest sample "
    "so far). A triangle marks each blow. When the block is full it's added to the spectrum and the next "
    "begins.</p>"
)
SPECTRUM_TIP = (
    "<p>The analyzer's average, updated as each block is added. Circles: each tone's true value, where it should "
    "show (folded back if it's above Nyquist). Dashed: the true spectrum (a random force's, or a triggered "
    "blow's, through the body), and the measurement noise's expected level. Shaded: above f<sub>s</sub>/2.56, where "
    "the anti-alias filter cuts in.</p>"
)
WINDOWS_TIP = (
    "<p>Each window's spectrum about a tone's line, against the offset in lines: the main lobe, how wide it is, and "
    "the sidelobes, how far they leak. A tone between lines is read at ±0.5.</p>"
)
SPECTROGRAM_TIP = "<p>One spectrum per block as each is added (the analyzer's block, window and overlap), in dB.</p>"
SENSOR_TIP = (
    "<p>A seismic mass in a case on the body, read by its motion relative to the case. The accelerometer's reading "
    "over the acceleration it should read, and a seismometer's over the displacement, against the frequency over "
    "the sensor's own f<sub>n</sub>; the band is ±5 %. Circles: where the tones sit.</p>"
)
BODY_TIP = (
    "<p>The body on its spring and damper, an accelerometer on it (magnified: the bar underneath is to scale; "
    "drawn 60 times a second, so a fast tone aliases on screen too). <b>Strike it:</b> click the mass. <b>Change "
    "it as it runs:</b> drag the handle on the mass's corner (heavier up or right), on the spring (stiffer up) or "
    "on the damper (more damping up).</p>"
)


def window_table() -> str:
    rows = "".join(
        f"<tr><td>{w.value}</td><td align='right'>{fixed(p.main_lobe, 0)}</td>"
        f"<td align='right'>{fixed(p.sidelobe_db, 0)}</td><td align='right'>{p.scalloping_db:.2f}</td>"
        f"<td align='right'>{p.enbw:.2f}</td><td align='right'>{p.coherent_gain:.3f}</td></tr>"
        for w, p in ((w, window_props(w)) for w in WINDOWS)
    )
    return (
        "<table cellspacing='0' cellpadding='3' border='1'><tr><th>Window</th><th>main lobe (lines each "
        "side)</th><th>highest sidelobe (dB)</th><th>scalloping loss (dB)</th><th>noise bandwidth (lines)</th>"
        f"<th>coherent gain</th></tr>{rows}</table>"
    )


NOTES_HTML = load_notes(
    "signals", figures=signals_figures.FIGURES, window_table=window_table(), trials=trials_html(TRIALS)
)

__all__ = ["NOTES_HTML", "PROBLEMS", "TIPS", "TRIALS", "Channel"]
