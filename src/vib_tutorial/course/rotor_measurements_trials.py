"""The Rotor measurements page's Things to try and practice problems (#478 Phase 6): its state's trials, each
loading its rotor into the Rotor builder, and the problems.

The state is `view_models/rotor_measurements.MeasureState`. The first three run a single mode (`System.SINGLE`, the
page's opening: 3000 rpm, ζ 2 %, to 6000 rpm and back); the rest the Rotor builder's opening rotor (its split critical
at 2584 and 2878 rpm, its pedestals' own swing at 4389), to a top speed of their own. Eleven, three over the page
standard's eight: the single mode is the fundamentals the rotor's eight build on (#705).
`tests/test_rotor_measurements_view.py` checks the trials' claims, `tests/test_practice.py` the problems;
`NOTES_HTML`, the Theory (`theory/rotor_measurements.html`), gathered without Qt.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import rotor_fits as rf
from ..core.practice import Prediction, Problem, Question, pick
from ..view_models.rotor_measurements import (
    PLAYBACK,
    TAB_BODE,
    TAB_FIT,
    TAB_MAC,
    Drive,
    Layout,
    MeasureState,
    System,
    Tracking,
)
from ..view_models.text import number as sig
from . import rotor_measurements_figures
from .links import load_notes, page_link
from .rotor_builder_trials import OPENING_ROTOR
from .trials_text import trials_html

SPLIT_TOP = 3600.0  # rpm: past the split critical
FAST = PLAYBACK.index(5.0)
BOTH_HALVES = (2400.0, 3100.0)  # rpm: the band round the split critical's two halves
UPPER = (2750.0, 3000.0)  # rpm: round its upper half alone
SWEPT = (2500.0, 3400.0)  # rpm: wide enough for a fast run's late and early peaks

PRACTICE_SETUP = MeasureState


def _single(name: str, note: str, **fields) -> MeasureState:
    """A single mode's trial: the page's own system, nothing loaded into the Rotor builder."""
    return MeasureState(name, note, system=System.SINGLE, **fields)


def _trial(name: str, note: str, **fields) -> MeasureState:
    fields.setdefault("top_rpm", SPLIT_TOP)
    return MeasureState(name, note, rotor=OPENING_ROTOR, **fields)


TRIALS = (
    _single(
        "One mode, run up quickly",
        "One mode on its own, damped 2 %, run up and coasted down at 2000 rpm/s. Watch where each leg peaks against "
        "the dotted steady curve, how high, and what follows the peak. Then set both ramps to 50 rpm/s and run it "
        "again.",
        accel=2000.0,
        decel=2000.0,
        tab=TAB_BODE,
        predict=Prediction(
            "One mode at 3000 rpm, damped 2 %, run up at 2000 rpm/s. Where does the 1X amplitude peak?",
            ("At 3000 rpm, as high as the steady peak", "Past 3000 rpm, lower", "Before 3000 rpm, higher"),
            1,
            why=(
                "That's the steady state: held at each speed long enough to build. A ramp moves on before it has.",
                "",
                "A ramp never gives the response more time to build than a steady speed: it peaks lower, not higher.",
            ),
        ),
    ),
    _single(
        "One mode, damped more",
        "The same ramps, 2000 rpm/s, on the mode damped 10 %. Set it beside the last run: where each leg peaks, "
        "and how high against the steady curve. Then try 0.5 % at 500 rpm/s.",
        accel=2000.0,
        decel=2000.0,
        zeta=10.0,
        tab=TAB_BODE,
        predict=Prediction(
            "The mode damped 10 % instead of 2 %, run up at the same 2000 rpm/s. How high does it peak against its "
            "own steady curve?",
            ("As far below it as at 2 %: the ramp is the same", "Nearly at it", "Further below it"),
            1,
            why=(
                "What counts is the ramp against the mode's own time to build, 1/(ζω<sub>n</sub>), five times shorter at 10 %.",
                "",
                "More damping builds the response faster: the run keeps up better, not worse.",
            ),
        ),
    ),
    _single(
        "One mode, a constant force",
        "The mode driven by a constant force turning with the shaft, the same size at every speed, in place of "
        "the unbalance (sized for the same steady peak). Watch the slow roll, the top speed, and the lag, against "
        "the unbalance's (Drive).",
        drive=Drive.CONSTANT,
        tab=TAB_BODE,
        predict=Prediction(
            "Driven by a constant force instead of its unbalance, what does a probe read at slow roll, a tenth of "
            "the critical?",
            (
                "Next to nothing, as an unbalance gives",
                "The force's static deflection, F/k",
                "As much as at the critical",
            ),
            1,
            why=(
                "An unbalance's force grows with Ω², so it is next to nothing at slow roll; this one doesn't.",
                "",
                "At the critical the response is amplified by 1/(2ζ); at slow roll there's no amplification.",
            ),
        ),
    ),
    _trial(
        "A slow run",
        "Up at 50 rpm/s and down again, through the split critical. Even this slowly the 2878 rpm half, damped "
        "only 0.62 %, is crossed in under a second: the run-up peaks 1 % late, the coast-down 1 % early, each "
        "lower than the steady curve (dotted). On the Fit tab the mean of the two legs lands on the critical "
        "within a fraction of a percent; the damping comes out high, the phase slope and the circle fit nearest.",
        accel=50.0,
        decel=50.0,
        playback=FAST,
        tab=TAB_BODE,
        checked=(1,),
        sensor=1,
        method=rf.Method.PHASE_SLOPE,
        band_lo=UPPER[0],
        band_hi=UPPER[1],
    ),
    _trial(
        "A fast run-up",
        "Up at 2000 rpm/s and down at 1000. The response has no time to build: the run-up peaks late, lower and "
        "wider, and rings after; the coast-down peaks early. Half-power reads the critical 10 % high going up and "
        "about 6 % low coming down, its damping four to six times too high; the mean of the two legs is within 3 %. "
        "Then switch the method to the swept fit, which models the run at its own ramps, and set it beside them.",
        accel=2000.0,
        decel=1000.0,
        tab=TAB_FIT,
        method=rf.Method.HALF_POWER,
        checked=(1,),
        sensor=1,
        band_lo=SWEPT[0],
        band_hi=SWEPT[1],
        predict=Prediction(
            "Run up at 2000 rpm/s through a critical whose half-power band is 36 rpm wide. Where does the 1X "
            "amplitude peak?",
            ("At the critical speed, lower", "Past the critical speed, lower", "Before the critical speed, higher"),
            1,
            why=(
                "The response lags the force's frequency: it's still building as the speed passes the critical.",
                "",
                "A ramp never gives the response more time to build than a steady speed: it peaks lower, not higher.",
            ),
        ),
    ),
    _trial(
        "A narrow tracking filter",
        "The band filter set to settle in 3 s, the run at 1000 rpm/s: the speed crosses the half-power band in a "
        "fraction of a second, long before the filter has settled. Its peak is clipped and late, beside the "
        "one-revolution DFT's on the same signals (switch the tracker above the tabs).",
        accel=1000.0,
        decel=1000.0,
        settling=3.0,
        tracking=Tracking.BAND,
    ),
    _trial(
        "45° probes on a split critical",
        "Supports softer sideways than up split the first critical in two, at 2584 rpm (sideways) and 2878 rpm "
        "(up), each whirl a straight line along x or y. A probe at 45° sees both halves at once. Half-power on one "
        "probe over both finds one peak between them, its damping nearly three times the upper half's. The MAC tab "
        "tells them apart: the measured shape is mode 1 at 2584 rpm and mode 2 at 2878.",
        accel=200.0,
        decel=200.0,
        tab=TAB_FIT,
        method=rf.Method.HALF_POWER,
        checked=(1,),
        sensor=1,
        band_lo=BOTH_HALVES[0],
        band_hi=BOTH_HALVES[1],
        predict=Prediction(
            "The critical is split in two, sideways and up, 300 rpm apart. What does a probe at 45° see through it?",
            ("Only the larger half", "Both halves, as two peaks", "Neither: it sits between them"),
            1,
            why=(
                "A probe reads the motion along it: at 45° it has a share of both the sideways and the up whirl.",
                "",
                "Between the two axes isn't at a node of either: it reads both, at about 70 % of each.",
            ),
        ),
    ),
    _trial(
        "Vertical and horizontal probes",
        "The same rotor with its probes up and sideways, along the split critical's two whirls: each probe sees "
        "one half almost alone. The MAC tab shows the measured shape matching each mode only near its own "
        "critical.",
        layout=Layout.XY,
        accel=200.0,
        decel=200.0,
        tab=TAB_MAC,
        band_lo=BOTH_HALVES[0],
        band_hi=BOTH_HALVES[1],
    ),
    _trial(
        "The pedestal moves too",
        "Up to 6000 rpm. At 4389 rpm the pedestals swing sideways on their supports with the shaft: the horizontal "
        "probe, reading the shaft less its housing, sees only a little, while the pedestal's transducer, "
        "integrated, sees two and a half times as much. Pick the bearing's pedestal H to show.",
        top_rpm=6000.0,
        layout=Layout.XY,
        checked=(4,),
        sensor=4,
        band_lo=4100.0,
        band_hi=4700.0,
    ),
    _trial(
        "A bowed shaft",
        "The shaft bowed 2 µm at midspan, against the heavy spot. At slow roll the probes already read the bow "
        "(0.3 µm this near the bearing). The bow pushes the same at every speed, the unbalance with Ω²: at 1600 rpm "
        "they cancel, and the amplitude dips to a null, its phase swinging round; the critical's peak is two thirds "
        "of the unbalance's alone. Slow-roll compensation takes the bow's reading off, not its push: the peak stays low. "
        "On the Fit tab, try the swept fit under each forcing, unbalance, bow and both: which do the vectors favor?",
        bow=2.0,
        bow_angle=180.0,
        accel=200.0,
        decel=200.0,
        predict=Prediction(
            "The shaft is bowed against its unbalance. Running up toward the critical, the 1X amplitude:",
            ("Rises from zero to the peak", "Starts at the bow, dips to a null, then peaks", "Stays at the bow"),
            1,
            why=(
                "At slow roll the probes read the bowed shaft's eccentricity, not zero.",
                "",
                "The unbalance's push grows with the square of the speed and takes over: it peaks at the critical.",
            ),
        ),
    ),
    _trial(
        "Runout",
        "The shaft's surface 8 µm out of round with a 4 µm spot of other material: the probes read them as motion "
        "at every speed, in the raw waveforms as a blip once a turn. Half-power is moved by them; the circle fit "
        "only shifts its circle. Turn on slow-roll compensation and they're gone.",
        runout=8.0,
        scratch=4.0,
        accel=200.0,
        decel=200.0,
        tab=TAB_FIT,
        method=rf.Method.HALF_POWER,
        checked=(1,),
        sensor=1,
    ),
)


# ------------------------------------------------------------------ problems
def _af(rng: np.random.Generator) -> Question:
    nc = pick(rng, (2400.0, 3000.0, 3600.0, 4800.0))
    zeta = pick(rng, (0.01, 0.02, 0.04, 0.08))
    width = round(2 * zeta * nc / 10) * 10
    n1, n2 = nc - width / 2, nc + width / 2
    af = nc / (n2 - n1)
    return Question(
        f"A run-up's 1X peaks at {sig(nc, 6)} rpm and falls to 1/√2 of the peak at {sig(n1, 6)} and {sig(n2, 6)} rpm. "
        "What is the critical's amplification factor, as API 684 works it out?",
        af,
        f"AF = N<sub>c</sub>/(N<sub>2</sub> − N<sub>1</sub>) = {sig(nc, 6)}/{sig(n2 - n1, 6)} = {sig(af, 4)}: ζ ≈ "
        f"1/(2 AF) = {sig(1 / (2 * af), 3)}. API 684 asks for a separation margin from the running speed when AF is "
        "over 2.5.",
        setup=dict(tab=TAB_FIT, method=rf.Method.HALF_POWER),
    )


def _phase_slope(rng: np.random.Generator) -> Question:
    nc = pick(rng, (2000.0, 2900.0, 4200.0))
    dphi = pick(rng, (20.0, 30.0, 45.0))
    dn = pick(rng, (20.0, 40.0, 60.0))
    zeta = 1 / (nc * math.radians(dphi) / dn)
    return Question(
        f"Through a critical at {sig(nc, 6)} rpm the 1X lag climbs fastest, {sig(dphi, 6)}° over {sig(dn, 6)} rpm. "
        "What is the damping ratio ζ, in %?",
        100 * zeta,
        f"dφ/dΩ = 1/(ζΩ<sub>n</sub>) at the critical: ζ = 1/(Ω<sub>n</sub> dφ/dΩ) = 1/({sig(nc, 6)} × "
        f"{sig(math.radians(dphi), 4)}/{sig(dn, 6)}) = {sig(100 * zeta, 3)} % (the angle in radians, both speeds in rpm).",
        unit="%",
        setup=dict(tab=TAB_FIT, method=rf.Method.PHASE_SLOPE),
    )


def _sweep(rng: np.random.Generator) -> Question:
    nc = pick(rng, (2500.0, 3000.0, 4000.0))
    zeta = pick(rng, (0.005, 0.01, 0.02))
    rate = pick(rng, (50.0, 200.0, 1000.0))
    crossing = 2 * zeta * nc / rate
    return Question(
        f"A critical at {sig(nc, 6)} rpm has ζ = {sig(100 * zeta, 3)} %. Run up at {sig(rate, 6)} rpm/s, how long (s) "
        "does the speed take to cross its half-power band?",
        crossing,
        f"The band is 2ζN<sub>c</sub> = {sig(2 * zeta * nc, 4)} rpm wide: {sig(2 * zeta * nc, 4)}/{sig(rate, 6)} = "
        f"{sig(crossing, 3)} s. The response builds up over about 1/(ζω<sub>n</sub>) = "
        f"{sig(1 / (zeta * nc * 2 * math.pi / 60), 3)} s: crossing in less, it never reaches the steady peak.",
        unit="s",
        setup=dict(tab=TAB_BODE),
    )


def _rotate(rng: np.random.Generator) -> Question:
    a = pick(rng, (20.0, 40.0, 60.0))
    b = pick(rng, (10.0, 30.0, 50.0))
    lag_a = pick(rng, (30.0, 90.0, 150.0))
    lag_b = pick(rng, (60.0, 120.0, 210.0))
    va = a * np.exp(-1j * math.radians(lag_a))
    vb = b * np.exp(-1j * math.radians(lag_b))
    vertical = abs(va + vb) / math.sqrt(2)
    return Question(
        f"Probes at 45°L and 45°R read 1X vectors of {sig(a, 6)} µm ∠{sig(lag_a, 6)}° and {sig(b, 6)} µm "
        f"∠{sig(lag_b, 6)}° (lags). What would a vertical probe at the same place read, in µm?",
        vertical,
        "A probe reads the motion along it. Vertical is halfway between the two: n<sub>V</sub> = (n<sub>L</sub> + "
        f"n<sub>R</sub>)/√2, so V<sub>V</sub> = (V<sub>L</sub> + V<sub>R</sub>)/√2, added as vectors: {sig(vertical, 3)} "
        "µm. Two probes at right angles read the whole orbit: any other direction follows from them.",
        unit="µm",
        setup=dict(layout=Layout.DIAGONAL),
    )


PROBLEMS = tuple(
    Problem(
        key, title, "rotor_measurements_page", f"See {page_link('rotor_measurements_page', anchor, section)}.", make
    )
    for key, title, anchor, section, make in (
        ("af", "The amplification factor", "fits", "Fitting a critical", _af),
        ("phase-slope", "Damping from the phase slope", "fits", "Fitting a critical", _phase_slope),
        ("sweep", "Crossing the half-power band", "ramp", "A run is not a steady state", _sweep),
        ("rotate", "Probes at 45°", "probes", "The probes", _rotate),
    )
)


NOTES_HTML = load_notes("rotor_measurements", trials=trials_html(TRIALS), figures=rotor_measurements_figures.FIGURES)
