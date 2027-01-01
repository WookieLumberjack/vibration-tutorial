"""The Rotor measurements page's Things to try and practice problems and tips (#478 Phase 6): its state's trials, each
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
    BAND,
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
        "(up), each whirl a straight line. Fit one 45° probe by half-power over both halves and set its damping beside "
        "the exact rows. On the MAC tab, check the 45°L probe too and keep the pair's MAC for the next trial.",
        accel=200.0,
        decel=200.0,
        tab=TAB_FIT,
        method=rf.Method.HALF_POWER,
        checked=(1,),
        sensor=1,
        band_lo=BOTH_HALVES[0],
        band_hi=BOTH_HALVES[1],
        predict=Prediction(
            'Supports softer sideways than up split the first critical in two, each whirl a straight line, sideways and up. What does one probe at 45° see through the split critical?',
            (
                'Only one half',
                'Both halves',
                'Neither half',
            ),
            1,
            why=(
                'At 45° the probe has a share of both whirls, the sideways one and the up one.',
                '',
                'Each whirl is a line, sideways or up, and a probe at 45° reads a share of each.',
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
        "The shaft bowed 2 µm at midspan, against the heavy spot: the bow pushes the same at every speed, the "
        "unbalance with Ω². Watch the 1X amplitude and phase from slow roll up through the critical, then turn on "
        "slow-roll compensation: what does it take off?",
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


def _bandwidth(rng: np.random.Generator) -> Question:
    settle = pick(rng, (0.1, 0.2, 0.5, 1.0))
    tau = settle / 5.83
    band = math.sqrt(math.sqrt(2) - 1) / (2 * math.pi * tau)
    return Question(
        f"A tracking analyzer's band filter (two first-order lags in series) is set to settle in T<sub>s</sub> = "
        f"{sig(settle, 6)} s. How wide (Hz) is its band either side of 1X?",
        band,
        f"Two lags of τ<sub>f</sub> settle to 98 % in 5.83τ<sub>f</sub>: τ<sub>f</sub> = {sig(settle, 6)}/5.83 = "
        f"{sig(tau, 3)} s, and B = √(√2 − 1)/(2πτ<sub>f</sub>) = 0.644/(2π × {sig(tau, 3)}) = {sig(band, 3)} Hz. A "
        "longer T<sub>s</sub> is narrower and quieter, but lags a fast critical.",
        unit="Hz",
    )


def _ramp_ratio(rng: np.random.Generator) -> Question:
    nc = pick(rng, (2000.0, 3000.0, 4000.0))
    zeta = pick(rng, (0.01, 0.02, 0.05))
    rate = pick(rng, (100.0, 500.0, 2000.0))
    wn, accel = nc * 2 * math.pi / 60, rate * 2 * math.pi / 60
    ratio = 2 * zeta**2 * wn**2 / accel
    return Question(
        f"A critical at {sig(nc, 6)} rpm has ζ = {sig(100 * zeta, 3)} %, and the rotor is run up through it at "
        f"{sig(rate, 6)} rpm/s. What is t<sub>cross</sub>/t<sub>build</sub>, the time to cross its half-power band "
        "over the time its response takes to build up?",
        ratio,
        f"t<sub>cross</sub>/t<sub>build</sub> = 2ζ²ω<sub>n</sub>²/Ω̇, with ω<sub>n</sub> = {sig(wn, 4)} rad/s and Ω̇ = "
        f"{sig(accel, 4)} rad/s²: 2 × {sig(zeta, 3)}² × {sig(wn, 4)}²/{sig(accel, 4)} = {sig(ratio, 3)}. Well above 1 "
        "the run follows the steady curve; below it the peak comes late, low and wide.",
        setup=dict(tab=TAB_BODE),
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
        ("bandwidth", "A band filter's width", "one-x", "The 1X vector and the keyphasor", _bandwidth),
        ("ramp-ratio", "Slow enough to follow?", "ramp", "A run is not a steady state", _ramp_ratio),
    )
)


# The page's tips, for the Qt page and the port (`native_data`).
BUILDER_LINK = "The rotor is the <a href='#builder'>Rotor builder</a>'s: change it there."  # its link, `#builder`

TRIALS_TIP = (
    "<p>Setups to come back to: the first three on a single mode, the rest each loading its rotor into the "
    "Rotor builder. Once you've run one, some ask you to predict what you'll see first.</p>"
)

TIPS = {
    "system": "<p><b>Single mode</b>: one mode on its own, its natural frequency and damping yours, to learn what a "
    "run does to a resonance before a real rotor's. <b>Rotor</b>: the Rotor builder's rotor, its modes and bearings "
    "as built there.</p>",
    "top": "<p>How fast the run goes before it coasts down. It starts at the Rotor builder's <i>Sweep to</i> "
    "({}), and follows it when that changes there; a Thing to try sets its own. Set it here to run this rotor "
    "higher or lower without changing the builder.</p>",
    "fn": "<p>The single mode's undamped natural frequency. The run goes to twice it and back.</p>",
    "zeta": "<p>The single mode's damping ratio, as a percentage of critical.</p>",
    "drive": "<p>What drives the single mode: its <b>unbalance</b>, a force growing with the speed squared, or a "
    "<b>constant force</b> turning with the shaft, the same size at every speed (as a bowed shaft's load). Each is "
    "sized for the same steady peak.</p>",
    "sensor": "<p>Check the sensors to plot and fit: the Bode, the polar plot and the Fit tab all use the checked "
    "ones, each in its own color. LSRF, LSCF and the swept fit fit them together, then each alone as a reference; "
    "half-power, the phase slope and the circle fit each one alone. The bearing last checked (or a probe clicked "
    "on the end view) is the one drawn end on, with its signals below. The MAC tab reads the checked ones too.</p>",
    "layout": "<p>Where the two probes at each bearing point: 45° either side of the top, as most machines have "
    "them, up and sideways, or angles of your own (set for the bearing shown).</p>",
    "angle": "<p>The probe's angle from the top, + to the right, seen from the rotor's far end (the shaft turning "
    "counterclockwise).</p>",
    "distance": "<p>How far the probes sit from their bearing along the shaft, inboard toward the span (negative: "
    "outboard). A bearing's journal hardly moves; a probe further in reads more of the shaft's bending.</p>",
    "accel": "<p>How fast the run goes up. The response takes time to build: fast, it never reaches its steady "
    "peak, and peaks late.</p>",
    "decel": "<p>How fast it coasts down from the top: the peaks come early.</p>",
    "settling": "<p>The band filter's settling time (to 98 % of a step), and beside it its band: how far from 1X it "
    "still passes half the power. The longer, the narrower its band and the less noise gets through, but the more "
    "it lags and clips a peak the speed sweeps through, and smooths away the ringing after it, which is real. Keep "
    "it shorter than the time the run takes to cross a critical's half-power band; the one-revolution DFT follows "
    "the shaft's own motion (the notes: <i>Which tracker is right?</i>).</p>",
    "noise": "<p>Noise on the probes' signals, µm RMS (the pedestals' transducers get the same share).</p>",
    "bow": "<p>A bowed shaft: an arc between the bearings, this much at midspan. It pushes with the shaft's own "
    "stiffness at every speed, and the probes read it at slow roll.</p>",
    "bow_angle": "<p>The bow's high side, from the heavy spot, in the direction of rotation. At 180° the two oppose: "
    "the amplitude dips to a null before the critical.</p>",
    "runout": "<p>The shaft's surface out of round under the probes, read as motion though nothing moves: an "
    "error, not a force.</p>",
    "scratch": "<p>A spot of other material or a scratch under the probes: a blip in the signal once a turn.</p>",
    "tracking": "<p>How the 1X vector is taken: a DFT over each revolution, keyphasor to keyphasor; or a band "
    "filter, two first-order lags round 1X, read at each keyphasor pulse.</p>",
    "legs": "<p>Which legs to show and fit: the run-up, the coast-down or both.</p>",
    "compensate": "<p>Subtract each sensor's slow-roll vector, what it read before the run, from every vector: the "
    "bow's and the runout's reading taken off.</p>",
    "integrate": "<p>The pedestals' velocities divided by iΩ: their displacement, to set beside the probes'.</p>",
    "method": "<p>How the critical's speed and damping are worked out from the vectors in the band: half-power, "
    "the phase's slope, a circle fit on one sensor, LSRF or LSCF on one sensor or all, or the swept fit: each mode "
    "modeled as the run drove it, at its ramp, read by its tracker, from the modes LSCF or half-power found. LSRF is "
    "LSCF's model in powers of iΩ rather than of e<sup>iΩΔt</sup>: there to set beside it, its own diagram and picks; "
    "the swept fit starts from LSCF's.</p>",
    "forcing": "<p>What the swept fit says drives each mode: an unbalance, growing with Ω²; a bow, the same at every "
    "speed; or both. On a machine you don't know which: try each.</p>",
    "weight": "<p>The vectors as measured, or divided by Ω²: an unbalance's force grows with Ω², so over Ω² the "
    "response is a frequency response times a constant.</p>",
    "band": "<p>The speeds the fit uses: drag it on the plot, or type it. <i>Auto</i> (the top at 0): from "
    f"{sig(100 * BAND, 2)} % below the lowest peak the checked sensors measured to as far above the highest "
    "(a run-up peaks late, a coast-down early), shown in the note under the table.</p>",
}

BODE_TIP = (
    "<p>Each checked sensor, in its own color: its 1X amplitude and phase lag against the speed, run-up solid, "
    "coast-down dashed, the steady response dotted. The lag climbs through 90° at each critical.</p>"
)

POLAR_TIP = (
    "<p>The checked sensors' 1X vectors as a polar plot, seen from the far end as the end view is: the amplitude out "
    "from the center, the lag clockwise (against the rotation, the arrow) from each sensor's zero, which sits where "
    "the sensor is mounted. The rim counts the first sensor's lag. A point is where the high spot was as the "
    "keyphasor mark passed its pickup, so on a round orbit both probes' points land together. Each critical is a "
    "loop; slow roll sits near the center.</p>"
)

SLOPE_TIP = (
    "<p>What phase slope reads: each sensor's lag over the band, each leg (unwrapped, as it's fitted), the point "
    "where it climbs fastest (the dot) and its slope there, fitted over the span between the small dots. ζ = 1/(Ω_n "
    "dφ/dΩ), the slope in radians per rpm: the steeper, the lighter the damping.</p>"
)

CIRCLE_TIP = (
    "<p>What the circle fit reads: each sensor's vectors over the band on a polar plot (as on the Bode tab), the points "
    "near the peak it fitted (dots), the circle through them and its center, and the vector at its Ω_n (the large "
    "dot): there the speed along the circle runs fastest. ζ comes from how the angle about the center sweeps with "
    "speed either side.</p>"
)

FIT_TIP = (
    "<p>The checked sensors' 1X vectors over the whole run as the fit takes them: velocities integrated, slow roll "
    "taken off and divided by Ω² (what an unbalance's push grows with) as set, each leg's over the largest in the "
    "band; the fit's curve over the band; half-power's peak, its peak/√2 line and its half-power speeds. The swept fit draws the "
    "run it models, and dotted beside it the same modes held steady at its speed and ζ: what the ramp bent. Drag "
    "the shaded band, or its edges, to choose what's fitted; the boxes follow.</p>"
)

STAB_TIP = (
    "<p>LSCF (or LSRF) fits a model of every order from 1 up and finds its poles; each row is one order's. A physical mode's "
    "pole holds its frequency as the order grows, so it stacks into a column; a computational one wanders. A pole "
    "is stable in frequency within 1 % of one at the order below, and in damping too within 5 %. The table's "
    "<i>Stable over</i> says how many orders each mode used held its frequency over, and how many of them its "
    "damping too (●): the leg's reading, listed first, has the most ●, as a tester picks. Each leg's diagram is its "
    "own. Hover a pole for its speed and ζ; click one to pick it, again to drop it; <i>Clear picks</i> drops them "
    "all.</p>"
)

MAC_TIP = (
    "<p>How alike the measured 1X vectors at each speed are to each exact whirl mode at that speed, read at the "
    "checked sensors: 1 the same shape, 0 nothing alike; a curve a mode the run passes, solid up, dashed down. The "
    "dashed verticals: the speeds the fit found its shapes at, listed in the table below.</p>"
)

WAVE_TIP = (
    "<p>The shown bearing's raw signals: its probes in µm, its pedestal's velocity in mm/s, noise and all. The "
    "ticks are the keyphasor's pulses, one each revolution.</p>"
)

END_TIP = (
    "<p>The shown bearing seen end on from the rotor's far end, the shaft turning counterclockwise: its two probes, "
    "the orbit they read (runout and noise included), and the shaft as a disk where the orbit is now, far bigger "
    "than to scale. On its rim: the keyphasor notch, which passes the pickup on the housing (90°R) once a turn, the "
    "pulse each phase lag is counted from; in red what no sensor reads, the heavy spot (and the bow's high side, a "
    "triangle); and the high spot (hollow), the side of the shaft the 1X orbit throws out, nearest the probes when "
    "they read their peak. Below the critical the high spot follows the heavy spot; through it, it falls 90° "
    "behind; above it, it sits opposite. Shown only where the 1X stands clear of the noise.</p>"
)

POLE_TIP = (
    "<p>Each row is a column of the diagram: poles stable in frequency, one an order. Click an order's cell to pick "
    "that pole, again to drop it; click the row's speed to pick the column's middle pole, as the fit would. Poles "
    "the fit used are shaded in its color, picks in yours.</p>"
)

LOAD_TIP = "<p>Load the Rotor builder's opening rotor into the builder, to use here as it is or change there.</p>"

RESET_TIP = "<p>Back to slow roll, the record cleared, held until started.</p>"

KEEP_TIP = (
    "<p>Keep the fit as it stands, listed under the table with what it was measured and fitted with (hover a "
    "kept row): change the ramps, the tracker, the sensors, the method or the band, fit again, and compare. "
    "Kept fits stay through new runs, until cleared.</p>"
)

CLEAR_KEPT_TIP = "<p>Drop the kept fits.</p>"

CLEAR_PICKS_TIP = "<p>Drop the poles picked on the diagram: the fit chooses its own again.</p>"

AUTO_TIP = (
    "<p>The exact modes against each other, read at the checked sensors: how far these sensors tell the modes "
    "apart. Off the diagonal near 0, they can; near 1, two modes look alike to them, and a measured shape can't "
    "say which it is. More sensors, or placed where the modes differ, pull it down (Test planning, later, "
    "picks sensors this way).</p>"
)

KEEP_MAC_TIP = (
    "<p>Keep the MAC against the speed, drawn dotted under its probes' layout: change the probes, run again "
    "and set the two side by side. Try a pair at right angles, then a custom pair that isn't. One kept a "
    "layout; kept through new runs until cleared.</p>"
)

CLEAR_MAC_TIP = "<p>Drop the kept MACs.</p>"


NOTES_HTML = load_notes("rotor_measurements", trials=trials_html(TRIALS), figures=rotor_measurements_figures.FIGURES)
