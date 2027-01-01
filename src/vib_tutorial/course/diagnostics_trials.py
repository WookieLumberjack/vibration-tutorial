"""The Machinery diagnostics page's Things to try and practice problems (#478 Phase 5): its state (Defaults,
trials and problems share it), the eight trials and its eleven problems.

The state is `DiagnosticsTrial`: the machine (`view_models/live_machine.LiveMachine`) as the page's controls set
it (the speed it heads for, the pinion's teeth, a gear fault, a bearing defect, a shaft fault, the noise), the
run-up the Run up button starts (to `run_to` over `run_s`; `run` starts one as the setup loads, once the machine
reaches `rpm`), the envelope's band, the tab and the Gear & bearing tab's view, and the playback; with fields no
control shows, which a problem may set: the casing's resonance (a knock finds it) and its low mode. The bearing is
a 6205 throughout. `tests/numbers/test_numbers_diagnostics.py` checks the trials' numbers and `tests/test_practice.py` the problems;
`NOTES_HTML`, the Theory (`theory/diagnostics.html`), gathered without Qt.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..core.diagnostics import Bearing, BearingFault, Casing, GearFault
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick
from ..view_models.live_machine import ShaftFault
from ..view_models.text import number as sig
from . import diagnostics_figures
from .links import load_notes, page_link
from .trials_text import trials_html

PAGE = "diagnostics_page"
TAB_RUNUP, TAB_GEAR, TAB_SHAFT = range(3)
VIEW_WHOLE, VIEW_MESH, VIEW_CEPSTRUM = range(3)
VIEWS = ("Whole spectrum", "Round the mesh", "Cepstrum")
GEAR_FAULTS = tuple(GearFault)
BEARING_FAULTS = tuple(BearingFault)
SHAFT_FAULTS = tuple(ShaftFault)
PLAYBACK = (0.1, 0.25, 0.5, 1.0)
REAL_TIME = PLAYBACK.index(1.0)
RAMP = 1000.0  # rpm/s: the speed box's ramp
TRIP = 0.5e-3  # m: the disk's whirl past which the run trips, as a machine's protection would stop it


# The page's tips (`native/app/src/diagnostics_page.rs`, `native/app/src/diagnostics_drawn.rs`), here so the port's export carries them.
TIPS = {
    "rpm": "<p>The speed the shaft heads for; the pinion and the bearing's inner race turn with it.</p>",
    "teeth": "<p>The pinion's teeth: the mesh is at teeth × the shaft's speed.</p>",
    "gear": "<p>An eccentric pinion modulates the mesh once a turn; a cracked tooth kicks it once a turn. "
    "Changed as it runs, the spectra start again from the change.</p>",
    "bearing": "<p>Where the pinion's bearing (a 6205, 9 balls) has its defect: each ball that meets it strikes "
    "it, ringing the casing.</p>",
    "shaft": "<p>A fault on the shaft, read by the probes at the disk: a breathing crack, a rub that bows it "
    "(Newkirk), or a journal its oil film heats on one side (Morton). Changed as it runs, the motion carries "
    "on.</p>",
    "noise": "<p>The rest of the machine, as white noise at the accelerometer, RMS.</p>",
    "run_to": "<p>The speed the run-up ends at.</p>",
    "run_s": "<p>How long it takes: the speed rises steadily.</p>",
    "run_up": "<p>Run up (or down) from the speed now, recording for the Run-up tab's maps.</p>",
    "knock": "<p>Knock the casing with a hammer (or press it on the drawing): it rings at its resonance, where "
    "the envelope's band belongs.</p>",
    "view": "<p>The casing's spectrum, the whole of it or round the mesh, or its cepstrum.</p>",
    "band": "<p>The band the envelope is taken in: round a resonance the strikes ring, clear of the mesh. Drag "
    "it on the whole spectrum.</p>",
}
STRIP_TIP = "<p>The accelerometer on the casing over the last fifth of a second, each change marked.</p>"
MAP_TIP = (
    "<p>The run-up's spectrum, each block's line against the speed then. Top: against frequency (the orders fan "
    "out, the casing's mode a band they light up). Bottom: against order, from the record resampled at equal "
    "angles (they stand still).</p>"
)
ORDERS_TIP = "<p>The 1X and 2X tracked through the run-up; dashed: their steady state at each speed.</p>"
SPECTRUM_TIP = (
    "<p>The casing's amplitude spectrum (flat-top window, averaged) since the last change: each tone reads its "
    "amplitude. Dotted: the mesh's harmonics. The shaded band is the envelope's: drag it, or its edges. Round "
    "the mesh, the dots are the lines at the mesh ± k × the shaft's speed.</p>"
)
CEPSTRUM_TIP = (
    "<p>The real cepstrum: the inverse FFT of the log power spectrum. Dotted: 1/the shaft's speed and its "
    "multiples; dashed: 1/the mesh.</p>"
)
ENVELOPE_TIP = (
    "<p>The spectrum of the envelope of the record band-passed to the shaded band: the strikes' rate. Dotted: the "
    "defect's frequency and its harmonics; dots: its sidebands.</p>"
)
ORBIT_TIP = "<p>The disk's center as the two probes read it over its last two turns (a fifth of a second at least, 4 s at most).</p>"
TREND_TIP = (
    "<p>The probe's 1X vector, a revolution a point, since the shaft last changed: its length the amplitude, its "
    "angle the phase. A rub's or a hot journal's bow makes it spiral, against the spin.</p>"
)
BODE_TIP = "<p>The probe's 1X, 2X and 3X against the speed, a revolution a point, since the shaft last changed.</p>"
TRIALS_TIP = (
    "<p>Setups to come back to, each showing a fault and how its signals give it away. Once you've "
    "handled the machine, some ask you to predict what you'll see first.</p>"
)
RESET_TIP = "<p>Start the machine again from rest, held until started.</p>"
BODY_TIP = (
    "<p>Left, the gearbox end on: the pinion on the shaft drives the wheel; the accelerometer sits on top of the "
    "casing. Beside the gears, the pinion's ball bearing, magnified: the balls roll round on their cage, and a "
    "defect flashes as a ball strikes it (an outer race's stays at the bottom, in the load zone; an inner race's "
    "turns with the shaft; a ball's rides round with the cage). <b>Press the casing</b> to knock it.</p>"
    "<p>Right, the shaft side on between its bearings, the disk's whirl magnified; the two proximity probes at "
    "the disk read it. A crack is the tick at midspan, opening as the shaft turns it to the bottom; a rub's ring "
    "is drawn round the disk; a hot journal glows at bearing A.</p>"
)


@dataclass(frozen=True)
class DiagnosticsTrial:
    """The page's state, and a trial (see the module)."""

    name: str = ""
    note: str = ""
    rpm: float = 1797.0  # the speed it heads for
    teeth: int = 27
    gear: GearFault = GearFault.NONE
    bearing: BearingFault = BearingFault.NONE
    shaft: ShaftFault = ShaftFault.NONE
    noise: float = 0.2  # m/s² RMS
    run_to: float = 4200.0  # rpm: the run-up's end
    run_s: float = 20.0  # s it takes
    run: bool = False  # a run-up started as the setup loads, from `rpm`
    low: float = 2550.0  # Hz: the envelope's band
    high: float = 3450.0
    resonance: float = 3000.0  # Hz: the casing's, which the impacts and a knock ring (no control: knock to find it)
    mode: float = 40.0  # Hz: the casing's low mode, which the shaft's 1X and 2X drive in a run-up
    tab: int = TAB_GEAR
    view: int = VIEW_WHOLE
    playback: int = REAL_TIME
    predict: Prediction | None = None  # asked once the reader has played

    def casing(self) -> Casing:
        return Casing(
            teeth=int(self.teeth),
            gear=self.gear,
            bearing_fault=self.bearing,
            noise=self.noise,
            resonance=self.resonance,
            mode=self.mode,
        )

    def band(self) -> tuple[float, float]:
        low, high = sorted((self.low, self.high))
        return low, max(high, low + 1.0)


PRACTICE_SETUP = DiagnosticsTrial

TRIALS = (
    DiagnosticsTrial(
        name="A healthy gearbox",
        note="The shaft turns at 1797 rpm (29.95 Hz) and drives a 27-tooth pinion: the mesh is at 27 × 29.95 = "
        "808.65 Hz, with harmonics at 1617 and 2426 Hz (Gear & bearing tab), the pinion's teeth meshing on the "
        "drawing. Beside them the shaft's 1X and 2X, its unbalance and misalignment through the casing's 40 Hz "
        "mode, and noise. Nothing stands above the floor round the mesh, and the record's kurtosis is 2.5, below "
        "a Gaussian's 3: a sum of steady sines is flatter-topped than noise. Change the speed and the lines move "
        "with it. Knock the casing: it rings at its 3 kHz resonance.",
        predict=Prediction(
            "A healthy gearbox: steady sines (the mesh, 1X, 2X) and noise. Against a Gaussian's 3, its record's kurtosis is…",
            (
                'below 3',
                'about 3',
                'well above 3',
            ),
            0,
            ordered=True,
            why=(
                '',
                "Steady sines are flatter-topped than noise: their sum's kurtosis is below 3.",
                "Only a fault's short kicks raise it above 3; steady sines are flatter-topped than noise.",
            ),
        ),
    ),
    DiagnosticsTrial(
        name="An eccentric pinion",
        note="The pinion runs out of true: once a turn the mesh grows and shrinks, and its phase swings, so <then>lines "
        "appear at 808.65 ± 29.95 Hz (Round the mesh), 0.23 and 0.08 m/s² beside the mesh's 1.0. Amplitude and "
        "phase modulation together make the pair unequal. One pair of sidebands is a smooth, once-a-turn change. "
        "Switch the fault on as it runs: the spectrum starts again from the change.",
        gear=GearFault.ECCENTRIC,
        view=VIEW_MESH,
    ),
    DiagnosticsTrial(
        name="A cracked tooth",
        note="One tooth is cracked: once a turn, for about one tooth's mesh, the mesh kicks. <then>A short event once a "
        "turn has a long family of sidebands, all about 0.04 m/s², spaced by the shaft's 29.95 Hz. The cepstrum "
        "gathers the whole family into one peak at 1/29.95 Hz = 33.4 ms, 0.12 against 0.025 for the healthy "
        "gear.",
        gear=GearFault.CRACK,
        view=VIEW_CEPSTRUM,
    ),
    DiagnosticsTrial(
        name="Outer race defect",
        note="A spall on the bearing's outer race (a 6205: 9 balls), in a noisier machine (1 m/s² RMS): a ball "
        "strikes it at BPFO = 3.585 × the shaft's speed = 107.4 Hz, the spall flashing on the drawing, and each "
        "strike rings the casing's 3 kHz resonance. The plain spectrum reads 0.057 m/s² at 107 Hz, where its "
        "floor is 0.042: lost. The record's kurtosis is about 3, like noise, but the band round 3 kHz has 5.5, and its "
        "envelope's spectrum has 0.45 m/s² at BPFO, then 0.34 and 0.24 at its harmonics, ten times its floor. "
        "Drag the band off the resonance and the lines sink into the floor.",
        bearing=BearingFault.OUTER,
        noise=1.0,
        predict=Prediction(
            "A spall on the outer race of a noisy machine: each ball's strike, at BPFO = 107.4 Hz, rings the casing's 3 kHz resonance. Where does the fault show most clearly?",
            (
                'The plain spectrum, at 107.4 Hz',
                'The plain spectrum, at 3 kHz',
                "The envelope's spectrum, at 107.4 Hz",
            ),
            2,
            why=(
                "The strikes are short, their energy spread high: at 107 Hz the plain spectrum's line barely clears the noise.",
                "The resonance rings there whatever rings it; the strikes' rate, BPFO, shows in the envelope of the band round it.",
                '',
            ),
        ),
    ),
    DiagnosticsTrial(
        name="Inner race defect",
        note="The defect on the inner race turns with the shaft, through the load zone at the bottom once a "
        "turn, so its strikes (at BPFI = 162.2 Hz) are hard, then soft: the envelope spectrum has BPFI with "
        "sidebands at ± 1X (0.16 and 0.13 m/s² beside 0.32), the mark of a defect that turns.",
        bearing=BearingFault.INNER,
        noise=1.0,
        predict=Prediction(
            'The defect on the inner race turns with the shaft, through the load zone at the bottom once a turn. What spaces the sidebands round BPFI?',
            (
                "± FTF, the cage's speed",
                "± 1X, the shaft's speed",
                'Nothing: it has none',
            ),
            1,
            why=(
                "The cage carries a ball's defect round; an inner race's turns with the shaft, through the load zone once a turn.",
                '',
                'Its strikes are hard at the bottom and soft at the top, once a turn: that swell and fade makes sidebands.',
            ),
        ),
    ),
    DiagnosticsTrial(
        name="A run-up through a resonance",
        note="The shaft runs up from 600 to 4200 rpm in 20 s, its unbalance (∝ speed²) and a misalignment (2X) "
        "driving the casing's 40 Hz mode (Run-up tab). Against frequency the orders fan out as rays and the mode "
        "is a band they light up as they cross it; against order they stand still. Tracked, the 1X peaks at 10.5 "
        "m/s² at 2445 rpm, close to the steady curve's 10.6 at 2407 rpm. The 2X peaks near 1250 rpm, half the "
        "speed, but at 0.65 m/s² against its steady 0.75: it sweeps through the mode twice as fast.",
        rpm=600.0,
        run=True,
        tab=TAB_RUNUP,
        predict=Prediction(
            "Run up in 20 s through the casing's 40 Hz mode, the 2X crossing it at half the speed, and so twice as fast as the 1X. Against its steady curve's peak, the tracked 2X's peak is…",
            (
                'a little lower',
                'the same',
                'higher',
            ),
            0,
            ordered=True,
            why=(
                '',
                'Sweeping through the mode twice as fast as the 1X, it has fewer cycles to build up: it peaks lower.',
                'A sweep never builds more than the steady response: with too few cycles, it peaks lower.',
            ),
        ),
    ),
    DiagnosticsTrial(
        name="A cracked shaft run up",
        note="A crack 40 % deep at midspan breathes: the shaft's weight opens it as it turns to the bottom and "
        "shuts it at the top, so the shaft's stiffness changes twice a turn. Run up from 500 to 2000 rpm in 15 s "
        "(Shaft tab): the probes' 1X peaks at the critical, 1590 rpm, but the 2X peaks too, at about 800 rpm, "
        "half of it, and a smaller 3X at about 540 rpm, a third. A 2X at half the critical in a run-up points to "
        "a crack.",
        rpm=500.0,
        shaft=ShaftFault.CRACK,
        run=True,
        run_to=2000.0,
        run_s=15.0,
        tab=TAB_SHAFT,
        predict=Prediction(
            "A crack 40 % deep at midspan, the shaft's weight opening and shutting it twice a turn, run up through its 1590 rpm critical. Besides the 1X at the critical, what peaks?",
            (
                'Nothing else',
                'A 2X near 800 rpm, half the critical',
                'A 2X at the critical itself',
            ),
            1,
            why=(
                "The crack's breathing changes the stiffness twice a turn, turning the weight's sag into a 2X force: it peaks where 2X meets the mode.",
                '',
                '2X meets the mode where twice the speed is the critical: at half the critical speed, about 800 rpm.',
            ),
        ),
    ),
    DiagnosticsTrial(
        name="Newkirk, then Morton",
        note="A ring round the disk, 15 µm wider than it, sits 10 µm below where the disk hangs, so the disk "
        "brushes its top as it whirls. At 1300 rpm, below the critical (1584 rpm), each brush heats the shaft on its high spot and bows it toward the rub: the bow "
        "rubs harder, and the 1X vector (Shaft tab) spirals out against the spin from 12 µm, faster and faster, "
        "until about 20 s in the protection trips at 0.5 mm: the Newkirk effect. Now pick Hot journal (Morton) "
        "and 1450 rpm: no rub at all, but the journal's oil film heats the side that passes the narrowest gap, "
        "and the bow spirals out the same way, from the bearing, more slowly: it trips about 37 s in.",
        rpm=1300.0,
        shaft=ShaftFault.RUB,
        tab=TAB_SHAFT,
        predict=Prediction(
            'The disk brushing a ring at 1300 rpm, below the 1584 rpm critical, each brush heating the shaft and bowing it toward the rub. What does the 1X vector do?',
            (
                'It settles',
                'It spirals out slowly, with the spin',
                'It spirals out against the spin, faster and faster',
            ),
            2,
            why=(
                'Below the critical the bow points toward the rub: it rubs harder, heats more, bows more, and the vector grows until the protection trips.',
                'It grows, but against the spin, the hot spot lagging, and faster and faster: the Newkirk effect.',
                '',
            ),
        ),
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
ENVELOPE_REACH = 0.15  # the band must hold the resonance ± this share (its strikes ring about 3ζ either side)
CLEAR_HZ = 20.0  # and keep this far from each mesh harmonic


def _mesh(rng: np.random.Generator) -> Question:
    rpm, teeth = pick(rng, (900, 1200, 1500, 1797, 2400, 3000)), int(pick(rng, (17, 23, 27, 31, 41, 53)))
    f = teeth * rpm / 60
    return Question(
        f"A {teeth}-tooth pinion turns at {sig(rpm, 6)} rpm. What is its mesh frequency?",
        f,
        f"The shaft turns at {sig(rpm, 6)}/60 = {number(rpm / 60, 4)} Hz, and a tooth meets its mate {teeth} times a "
        f"turn: f<sub>m</sub> = {teeth} × {number(rpm / 60, 4)} = {number(f, 4)} Hz.",
        unit="Hz",
        tolerance=0.01,
        setup=dict(rpm=float(rpm), teeth=teeth),
    )


def _sideband(rng: np.random.Generator) -> Question:
    rpm, teeth = pick(rng, (900, 1200, 1500, 1797, 2400)), int(pick(rng, (19, 27, 33, 41)))
    k = int(pick(rng, (1, 2)))
    shaft = rpm / 60
    f = teeth * shaft - k * shaft
    return Question(
        f"An eccentric {teeth}-tooth pinion at {sig(rpm, 6)} rpm modulates its mesh once a turn. At what frequency is the "
        f"{'first' if k == 1 else 'second'} sideband below the mesh?",
        f,
        f"The mesh is at {teeth} × {number(shaft, 4)} = {number(teeth * shaft, 4)} Hz, and the sidebands are spaced "
        f"by the shaft's {number(shaft, 4)} Hz: {number(teeth * shaft, 4)} − {k} × {number(shaft, 4)} = "
        f"{number(f, 4)} Hz.",
        unit="Hz",
        tolerance=0.005,
        setup=dict(rpm=float(rpm), teeth=teeth, gear=GearFault.ECCENTRIC, view=VIEW_MESH),
    )


def _bpfo(rng: np.random.Generator) -> Question:
    n, d, D = int(pick(rng, (8, 9, 10, 12, 16))), pick(rng, (6, 8, 10, 12)), pick(rng, (40, 50, 60, 80))
    rpm = pick(rng, (900, 1500, 1800, 3000))
    f = Bearing(n, d / 1e3, D / 1e3).frequencies(rpm / 60)["BPFO"]
    return Question(
        f"A ball bearing has {n} balls {sig(d, 6)} mm across on a {sig(D, 6)} mm pitch circle, contact angle 0, its inner race "
        f"on a shaft at {sig(rpm, 6)} rpm. At what frequency does a ball strike a spall on its outer race (BPFO)?",
        f,
        f"BPFO = (n f<sub>r</sub>/2)(1 − d/D) = ({n} × {number(rpm / 60, 4)}/2)(1 − {sig(d, 6)}/{sig(D, 6)}) = {number(f, 4)} Hz.",
        unit="Hz",
        tolerance=0.01,
        setup=dict(rpm=float(rpm), bearing=BearingFault.OUTER, tab=TAB_GEAR),
    )


def _bpfi_sideband(rng: np.random.Generator) -> Question:
    n, d, D = int(pick(rng, (8, 9, 10, 12))), pick(rng, (6, 8, 10)), pick(rng, (40, 50, 60))
    angle, rpm = pick(rng, (0, 15, 25)), pick(rng, (1200, 1797, 2400))
    shaft = rpm / 60
    bpfi = Bearing(n, d / 1e3, D / 1e3, angle).frequencies(shaft)["BPFI"]
    return Question(
        f"A spall on the inner race of a bearing with {n} balls {sig(d, 6)} mm across on a {sig(D, 6)} mm pitch circle, contact "
        f"angle {sig(angle, 6)}°, on a shaft at {sig(rpm, 6)} rpm. Its envelope spectrum has BPFI with a sideband below it. At "
        "what frequency is that sideband?",
        bpfi - shaft,
        f"BPFI = (n f<sub>r</sub>/2)(1 + (d/D) cos α) = ({n} × {number(shaft, 4)}/2)(1 + {sig(d, 6)}/{sig(D, 6)} × "
        f"{number(math.cos(math.radians(angle)), 4)}) = {number(bpfi, 4)} Hz. The defect turns with the shaft, "
        f"through the load zone once a turn, so the sidebands are ± 1X: {number(bpfi, 4)} − {number(shaft, 4)} = "
        f"{number(bpfi - shaft, 4)} Hz.",
        unit="Hz",
        tolerance=0.01,
        setup=dict(rpm=float(rpm), bearing=BearingFault.INNER, noise=1.0, tab=TAB_GEAR),
    )


def _quefrency(rng: np.random.Generator) -> Question:
    rpm = pick(rng, (600, 900, 1200, 1797, 2400, 3600))
    q = 60 / rpm * 1000
    return Question(
        f"A cracked tooth on a pinion at {sig(rpm, 6)} rpm gives a long family of sidebands round the mesh. At what "
        "quefrency is the cepstrum's peak?",
        q,
        f"The sidebands are spaced by the shaft's speed, {number(rpm / 60, 4)} Hz, and a family spaced Δf becomes a "
        f"peak at 1/Δf = {number(q)} ms.",
        unit="ms",
        tolerance=0.01,
        setup=dict(rpm=float(rpm), gear=GearFault.CRACK, tab=TAB_GEAR, view=VIEW_CEPSTRUM),
    )


def _crossing(rng: np.random.Generator) -> Question:
    mode, order = pick(rng, (25, 30, 40, 50, 60)), int(pick(rng, (1, 2, 3)))
    rpm = 60 * mode / order
    return Question(
        f"A run-up passes a casing mode at {sig(mode, 6)} Hz. At what shaft speed does the {order}X order cross it?",
        rpm,
        f"The {order}X order is at {order} × the shaft's speed, so it meets {sig(mode, 6)} Hz when the shaft turns at "
        f"{sig(mode, 6)}/{order} = {number(mode / order)} Hz, {number(rpm)} rpm.",
        unit="rpm",
        tolerance=0.01,
        setup=dict(mode=float(mode), rpm=60.0, run_to=float(min(6000, 2 * rpm)), run=True, tab=TAB_RUNUP),
    )


def _envelope_shows(rng: np.random.Generator) -> Question:
    return Question(
        "A spall on a bearing's outer race in a noisy gearbox (1 m/s² RMS). Where does its strike rate, BPFO, stand "
        "out clearly?",
        0,
        "In the envelope spectrum: the band round the 3 kHz resonance has a kurtosis of 5.5 and its envelope reads "
        "0.45 m/s² at BPFO, ten times its floor. The plain spectrum reads 0.057 m/s² there, on a floor of 0.042: "
        "lost.",
        choices=("In the envelope spectrum", "In the plain spectrum", "In both", "In neither"),
        why=(
            "",
            "In the plain spectrum BPFO reads 0.057 m/s² on a floor of 0.042: lost in the gearbox's noise.",
            "The plain spectrum loses it in the noise (0.057 on 0.042); only the envelope, round the 3 kHz "
            "resonance, shows it.",
            "The envelope of the band round the 3 kHz resonance reads 0.45 m/s² at BPFO, ten times its floor.",
        ),
        setup=dict(bearing=BearingFault.OUTER, noise=1.0, tab=TAB_GEAR),
        predict=True,
    )


def _inner_sidebands(rng: np.random.Generator) -> Question:
    return Question(
        "A spall on the inner race, turning with the shaft. What sidebands does BPFI have in the envelope spectrum?",
        0,
        "± 1X: the defect passes through the load zone once a turn of the shaft, so its strikes swell and fade at "
        "the shaft's speed (0.16 and 0.13 m/s² beside 0.32). A ball's defect gives ± FTF, the cage's.",
        choices=("± 1X, the shaft's speed", "± FTF, the cage's speed", "± BPFO", "None"),
        why=(
            "",
            "That's a ball's defect, which turns with the cage. An inner-race defect turns with the shaft, through "
            "the load zone once a turn: ± 1X.",
            "The sidebands are the rate the strikes swell and fade at: the defect's pass through the load zone, "
            "once a turn of the shaft.",
            "The defect passes through the load zone once a turn of the shaft, so its strikes swell and fade at 1X: "
            "sidebands at ± 1X.",
        ),
        setup=dict(bearing=BearingFault.INNER, noise=1.0, tab=TAB_GEAR),
        predict=True,
    )


def _healthy_kurtosis(rng: np.random.Generator) -> Question:
    return Question(
        "A healthy gearbox: its shafts, its mesh and a little noise. What is the record's kurtosis, against a "
        "Gaussian's 3?",
        0,
        "Below 3 (2.5): a sum of steady sines is flatter-topped than noise (a sine alone has 1.5). Impacts raise it.",
        choices=("Below 3", "About 3", "Well above 3"),
        why=(
            "",
            "That's Gaussian noise; a sum of steady sines is flatter-topped (a sine alone has 1.5).",
            "Impacts raise it well above 3; a healthy gearbox's steady sines keep it below.",
        ),
        setup=dict(),
        predict=True,
    )


def _fast_run(rng: np.random.Generator) -> Question:
    return Question(
        "The run-up through the 40 Hz casing mode is made five times faster (4 s, not 20). What happens to the 1X's "
        "peak as tracked?",
        0,
        "It peaks lower and later: 8.9 m/s² at 2531 rpm against the steady curve's 10.6 at 2407. The 1X crosses the "
        "mode's half-power band in about six of its cycles, too few for the response to build up.",
        choices=("It peaks lower and later", "It peaks higher and earlier", "It doesn't change"),
        why=(
            "",
            "A fast run gives the response too few cycles to build up: it peaks lower, and late, as the build-up lags.",
            "The 1X crosses the half-power band in about six of its cycles, too few to build up: lower and later.",
        ),
        setup=dict(rpm=600.0, run_s=4.0, run=True, tab=TAB_RUNUP),
        predict=True,
    )


def _harmonics(rpm: float, teeth: int) -> list[float]:
    return [h * teeth * rpm / 60 for h in range(1, 4)]


def _band_spec(rng: np.random.Generator) -> Question:
    # A mesh harmonic just outside the band the resonance needs, so the band has a side it can't widen to.
    for _ in range(100):
        fr = pick(rng, (2000, 2500, 3500, 4000, 5000, 6000))
        h, side, gap = int(pick(rng, (1, 2, 3))), pick(rng, (-1, 1)), pick(rng, (0.2, 0.25, 0.3))
        teeth = int(pick(rng, (17, 21, 27, 33, 41)))
        rpm = round(60 * fr * (1 + side * gap) / (h * teeth))
        if not 600 <= rpm <= 6000:
            continue
        lo, hi = fr * (1 - ENVELOPE_REACH), fr * (1 + ENVELOPE_REACH)
        design = (math.floor(lo) - 5.0, math.ceil(hi) + 5.0)
        mesh = _harmonics(rpm, teeth)
        if all(m < design[0] - 3 * CLEAR_HZ or m > design[1] + 3 * CLEAR_HZ for m in mesh):
            break
    near = min(mesh, key=lambda m: abs(m - fr))

    def goal(t: DiagnosticsTrial) -> tuple[Requirement, ...]:
        low, high = sorted((t.low, t.high))
        harmonics = _harmonics(t.rpm, int(t.teeth))
        inside = [m for m in harmonics if low - CLEAR_HZ < m < high + CLEAR_HZ]
        return (
            kept("Shaft speed", t.rpm, float(rpm), "rpm"),
            kept("Pinion teeth", t.teeth, teeth),
            kept("Resonance", t.resonance, fr, "Hz"),
            at_most("The band's bottom", low, lo, "Hz"),
            at_least("The band's top", high, hi, "Hz"),
            Requirement(
                f"No mesh harmonic within {sig(CLEAR_HZ, 6)} Hz of the band",
                ", ".join(f"{number(m, 4)} Hz" for m in inside) or "none",
                not inside,
            ),
        )

    return Question(
        f"A {teeth}-tooth pinion at {sig(rpm, 6)} rpm; the bearing's strikes ring a casing resonance at {sig(fr, 6)} Hz. Choose "
        f"the envelope's band so that it holds the resonance ± {sig(100 * ENVELOPE_REACH, 6)} % and no mesh harmonic comes "
        f"within {sig(CLEAR_HZ, 6)} Hz of it.",
        0,
        f"The band needs {number(lo, 4)} to {number(hi, 4)} Hz. The mesh is at {number(mesh[0], 4)} Hz, its "
        f"harmonics at {number(mesh[1], 4)} and {number(mesh[2], 4)} Hz; the nearest, {number(near, 4)} Hz, sits "
        f"{'above' if near > fr else 'below'} the resonance, so the band can't stretch that way. "
        f"{sig(design[0], 6)} to {sig(design[1], 6)} Hz does.",
        setup=dict(rpm=float(rpm), teeth=teeth, resonance=float(fr), bearing=BearingFault.OUTER, tab=TAB_GEAR),
        goal=goal,
        design=dict(
            rpm=float(rpm),
            teeth=teeth,
            resonance=float(fr),
            bearing=BearingFault.OUTER,
            low=design[0],
            high=design[1],
            tab=TAB_GEAR,
        ),
    )


PROBLEMS = tuple(
    Problem(key, title, "diagnostics_page", f"See {page_link('diagnostics_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("mesh", "The mesh frequency", "gears", "Gear-mesh sidebands", _mesh),
        ("sideband", "A sideband", "gears", "Gear-mesh sidebands", _sideband),
        ("bpfo", "BPFO", "envelope", "Bearings and the envelope", _bpfo),
        ("bpfi-sideband", "An inner race's sideband", "envelope", "Bearings and the envelope", _bpfi_sideband),
        ("quefrency", "The cepstrum's peak", "cepstrum", "The cepstrum", _quefrency),
        ("crossing", "An order meets a mode", "orders", "Run-ups and order tracking", _crossing),
        ("envelope-shows", "Predict: where BPFO shows", "envelope", "Bearings and the envelope", _envelope_shows),
        (
            "inner-sidebands",
            "Predict: an inner race's sidebands",
            "envelope",
            "Bearings and the envelope",
            _inner_sidebands,
        ),
        (
            "healthy-kurtosis",
            "Predict: a healthy kurtosis",
            "machines",
            "What a machine's vibration says",
            _healthy_kurtosis,
        ),
        ("fast-run", "Predict: a fast run-up", "orders", "Run-ups and order tracking", _fast_run),
        ("band-spec", "Spec: the envelope's band", "envelope", "Bearings and the envelope", _band_spec),
    )
)

NOTES_HTML = load_notes(
    "diagnostics", figures=diagnostics_figures.FIGURES, problems=PROBLEMS, trials=trials_html(TRIALS)
)

__all__ = [
    "BEARING_FAULTS",
    "BODE_TIP",
    "BODY_TIP",
    "CEPSTRUM_TIP",
    "ENVELOPE_TIP",
    "GEAR_FAULTS",
    "MAP_TIP",
    "NOTES_HTML",
    "ORBIT_TIP",
    "ORDERS_TIP",
    "PRACTICE_SETUP",
    "PROBLEMS",
    "RESET_TIP",
    "SHAFT_FAULTS",
    "SPECTRUM_TIP",
    "STRIP_TIP",
    "TIPS",
    "TREND_TIP",
    "TRIALS",
    "TRIALS_TIP",
    "VIEWS",
    "DiagnosticsTrial",
]
