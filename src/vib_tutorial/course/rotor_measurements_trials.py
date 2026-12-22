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
            "You ran it up at 2000 rpm/s. Run up at 50 rpm/s instead, forty times slower: where will the 1X "
            "amplitude peak?",
            (
                "Past 3000 rpm and lower, as at 2000 rpm/s",
                "Nearly at 3000 rpm, nearly as high as the steady peak",
                "Before 3000 rpm",
            ),
            1,
            why=(
                "Slower gives the response more time to build at each speed: the run follows the steady curve more "
                "closely, not less.",
                "",
                "A run-up's response still lags the speed: slower, it peaks nearer the critical, never before it.",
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
            "Now damped 0.5 % and run up at 500 rpm/s, four times slower than this. Against its own steady curve, it "
            "peaks:",
            (
                "Nearer than at 10 %: the ramp is four times slower",
                "Nearly at it, as at 10 %",
                "Far below it, further than the 2 % run at 2000 rpm/s",
            ),
            2,
            why=(
                "The ramp is four times slower, but the mode builds twenty times slower than at 10 %: what counts is "
                "2ζ²ω<sub>n</sub>²/Ω̇, the damping squared over the ramp.",
                "At 0.5 % the mode takes twenty times longer to build than at 10 %: a ramp four times slower doesn't "
                "make that up.",
                "",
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
            "Switch Drive back to the unbalance, sized for the same peak. At the top speed, twice the critical, it "
            "reads:",
            ("The same as the constant force", "Four times as much", "A quarter as much"),
            1,
            why=(
                "Sized for the same peak, the two match at the critical; away from it the unbalance's force grows "
                "with Ω², the constant force's doesn't.",
                "",
                "The unbalance's force is the one that grows with speed: above the critical it's the larger.",
            ),
        ),
    ),
    _trial(
        "A slow run",
        "Up at 50 rpm/s and down again, through the split critical, played fast. Watch where each leg peaks "
        "against the steady curve (dotted), and how high. Then on the Fit tab set each method's speed and damping "
        "beside the exact row: which comes nearest, and is it the speed or the damping that suffers?",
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
        "Up at 2000 rpm/s and down at 1000, twenty times faster than the slow run. Read what half-power makes of "
        "each leg and of their mean against the exact row. Keep the fit, then switch the method to the swept fit, "
        "which models the run at its own ramps, and set the two side by side.",
        accel=2000.0,
        decel=1000.0,
        tab=TAB_FIT,
        method=rf.Method.HALF_POWER,
        checked=(1,),
        sensor=1,
        band_lo=SWEPT[0],
        band_hi=SWEPT[1],
        predict=Prediction(
            "Now the swept fit, which models the run at its own ramps, on the same vectors. The damping it finds:",
            (
                "As high as half-power's: the vectors are the same",
                "Near the exact 0.62 %",
                "Below the exact",
            ),
            1,
            why=(
                "Half-power reads the run's width as damping; the swept fit models the ramp that made it wide.",
                "",
                "It models the ramp's widening, not more: the damping that's there, it keeps.",
            ),
        ),
    ),
    _trial(
        "A narrow tracking filter",
        "The band filter set to settle in 3 s, the run at 1000 rpm/s. Set its peak, where and how high, beside "
        "the one-revolution DFT's on the same signals (switch the tracker above the tabs), and work out how long "
        "the speed takes to cross the half-power band.",
        accel=1000.0,
        decel=1000.0,
        settling=3.0,
        tracking=Tracking.BAND,
    ),
    _trial(
        "45° probes on a split critical",
        "Supports softer sideways than up split the first critical in two, at 2584 rpm (sideways) and 2878 rpm "
        "(up), each whirl a straight line along x or y. The probes are at 45°. Fit one probe by half-power over "
        "both halves and set its damping beside the exact rows; then try LSCF and the swept fit. On the MAC tab, check "
        "its 45°L probe too (a MAC at one sensor is always 1) and keep this pair's MAC to set beside the next trial's.",
        accel=200.0,
        decel=200.0,
        tab=TAB_FIT,
        method=rf.Method.HALF_POWER,
        checked=(1,),
        sensor=1,
        band_lo=BOTH_HALVES[0],
        band_hi=BOTH_HALVES[1],
        predict=Prediction(
            "The next trial puts the probes up and sideways instead, along the two whirls. What does each probe see "
            "through the split critical?",
            ("Both halves, as the 45° probes do", "Mostly one half each", "Neither half"),
            1,
            why=(
                "A probe at 45° has a share of both whirls; along one whirl, a probe is nearly square to the other.",
                "",
                "Each whirl is a line along x or y: the probe along it reads it in full.",
            ),
        ),
    ),
    _trial(
        "Vertical and horizontal probes",
        "The same rotor with its probes up and sideways, along the split critical's two whirls. Check one probe, "
        "then the other, and set what each sees beside the 45° pair's; then look at the MAC tab against the "
        "speed.",
        layout=Layout.XY,
        accel=200.0,
        decel=200.0,
        tab=TAB_MAC,
        band_lo=BOTH_HALVES[0],
        band_hi=BOTH_HALVES[1],
    ),
    _trial(
        "The pedestal moves too",
        "Up to 6000 rpm, through a third critical at 4389 rpm. A probe reads the shaft less its housing; the "
        "pedestal's transducer reads the housing. Check bearing 1's horizontal probe and its pedestal's H, and "
        "set what each reads at 4389 rpm side by side.",
        top_rpm=6000.0,
        layout=Layout.XY,
        checked=(4,),
        sensor=4,
        band_lo=4100.0,
        band_hi=4700.0,
    ),
    _trial(
        "A bowed shaft",
        "The shaft bowed 2 µm at midspan, against the heavy spot. The bow pushes the same at every speed, the "
        "unbalance with Ω². Watch the 1X amplitude and phase from slow roll up through the critical, then set the "
        "bow to 0 µm and run again. Then turn on slow-roll compensation: what does it take off? On the Fit tab, "
        "try the swept fit under each forcing, unbalance, bow and both: which do the vectors favor?",
        bow=2.0,
        bow_angle=180.0,
        accel=200.0,
        decel=200.0,
        predict=Prediction(
            "Now turn on slow-roll compensation, which takes the vector read at slow roll off every reading. The "
            "critical's peak:",
            ("Rises to the unbalance's alone: the bow is taken off", "Stays where it is", "Drops to nothing"),
            1,
            why=(
                "It takes off the bow's reading, a few tenths of a µm; the bow's push on the rotor goes on at every "
                "speed, and so does what it cancels.",
                "",
                "Only the slow-roll vector is taken off: the response to the unbalance stays.",
            ),
        ),
    ),
    _trial(
        "Runout",
        "The shaft's surface 8 µm out of round with a 4 µm spot of other material. Look at the raw waveforms and "
        "at slow roll, then on the Fit tab set half-power beside the circle fit. Then turn on slow-roll "
        "compensation and fit again.",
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
