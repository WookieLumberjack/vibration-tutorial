"""The Rotor builder page's Things to try and practice problems: its trials (each a `BuilderState`, the page's
state, `view_models/rotor_builder.py`) and their rotors, the problems, each worked from its printed numbers with
core/rotor_builder.py (`first_mode`: a rotor's slowest mode at a speed), the page's tips and its tools' hints
(the Python page's, and the egui port's through `native/data/rotor_builder_page.json`), and the notes (Qt-free).

`RotorBuilderPage.apply_trial` applies a trial; the page re-exports `TRIALS` and `PROBLEMS`, where the practice
window and the Theory tab look for them. `tests/test_rotor_builder.py` checks the trials' numbers,
`tests/test_practice.py` the problems.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from ..core.fluid_bearing import JournalBearing
from ..core.frame import STEEL
from ..core.magnetic_bearing import MagneticBearing
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, kept, number, pick
from ..core.rotor_builder import (
    DISC_LIBRARY,
    RPM,
    TWO_PI,
    Bearing,
    BearingKind,
    Disc,
    Pedestal,
    Rotor,
    RotorError,
    Seal,
    Section,
    Theory,
    assemble,
    modes,
    pinned_ends,
    solid_disc,
    uniform,
)
from ..core.rotor_builder_sweep import sweep
from ..view_models.rotor_builder import TAB_ASSEMBLY, TAB_CAMPBELL, TAB_RESPONSE, BuilderState, Matrix, Start
from ..view_models.text import number as sig
from . import rotor_builder_figures
from .links import load_notes, page_link
from .trials_text import trials_html

# ------------------------------------------------------------------ the page's tips
# (the Python page's, and the port's through `native/data/rotor_builder_page.json`)
TIPS = {
    "length": "<p>The section's length along the shaft. Parts past it move with its end.</p>",
    "outer": "<p>The section's outside diameter: its I grows as D⁴, its mass as D².</p>",
    "inner": "<p>The section's bore (0: solid). A hollow shaft is stiffer for its mass.</p>",
    "material": "<p>Steel (210 GPa, 7850 kg/m³), aluminum (70 GPa, 2700) or titanium (114 GPa, 4430).</p>",
    "elements": "<p>Beam elements in the section (more where a part cuts it): more find the higher modes better.</p>",
    "z": "<p>Where the part sits along the shaft, from its left end.</p>",
    "library": "<p>A disk from the library, by material and size (its mass and inertias worked out from them), or "
    "Custom, by its mass and inertias.</p>",
    "disc_mass": "<p>The disk's mass, on its x and y.</p>",
    "ip": "<p>The polar moment of inertia, about the spin axis: the gyroscopic moment I<sub>p</sub>Ω × the tilt "
    "rate.</p>",
    "id": "<p>The diametral moment of inertia, about a diameter: on the slopes θx and θy.</p>",
    "diameter": "<p>The disk's diameter (drawn; from the library, it sets the inertias).</p>",
    "thickness": "<p>The disk's thickness (drawn; from the library, it sets the inertias).</p>",
    "bearing_kind": "<p>Springs and dampers to the ground; a plain journal bearing's oil film, its stiffness and "
    "damping changing with the speed and its load; or an active magnetic bearing under PID control.</p>",
    "kxx": "<p>The bearing's stiffness along x (sideways).</p>",
    "kyy": "<p>The bearing's stiffness along y (up).</p>",
    "kxy": "<p>Cross-coupled stiffness: a push along x from a displacement in y, f<sub>x</sub> = −k<sub>xy</sub> y. "
    "k<sub>xy</sub> = −k<sub>yx</sub> feeds a forward whirl.</p>",
    "kyx": "<p>Cross-coupled stiffness: f<sub>y</sub> = −k<sub>yx</sub> x.</p>",
    "cxx": "<p>The bearing's damping along x.</p>",
    "cyy": "<p>The bearing's damping along y.</p>",
    "pedestal": "<p>Sit the bearing in a pedestal: a block of its own mass on springs and dampers to the ground, so "
    "the bearing works across the gap between the journal and the pedestal, and the pedestal moves too. Click "
    "its block under the bearing to see its forces. Adding or removing one stops the run.</p>",
    "ped_mx": "<p>The pedestal's mass moving sideways (x): its effective mass that way, which a frame under it may "
    "make larger than up.</p>",
    "ped_my": "<p>The pedestal's mass moving up and down (y).</p>",
    "ped_kx": "<p>The pedestal's support stiffness to the ground sideways: usually the softer way.</p>",
    "ped_ky": "<p>The pedestal's support stiffness to the ground up and down.</p>",
    "ped_cx": "<p>The pedestal's support damping sideways.</p>",
    "ped_cy": "<p>The pedestal's support damping up and down.</p>",
    "film_length": "<p>The oil film's axial length L<sub>b</sub>.</p>",
    "film_diameter": "<p>The journal's diameter D<sub>b</sub> (the shaft's, where it sits).</p>",
    "clearance": "<p>The radial clearance c<sub>r</sub> between the journal and its bearing.</p>",
    "viscosity": "<p>The oil's viscosity μ<sub>oil</sub>.</p>",
    "gap": "<p>Each magnet's air gap with the journal centered.</p>",
    "bias": "<p>The bias current in every coil.</p>",
    "kp": "<p>The PID's proportional gain: k<sub>i</sub>k<sub>p</sub> has to beat the magnets' k<sub>m</sub>.</p>",
    "ki": "<p>The PID's integral gain (0: none).</p>",
    "kd": "<p>The PID's derivative gain: the bearing's damping.</p>",
    "amplifier": "<p>The amplifier's bandwidth: its lag turns the damping negative above it.</p>",
    "seal_k": "<p>The seal's direct stiffness, on x and y.</p>",
    "seal_c": "<p>The seal's direct damping.</p>",
    "swirl": "<p>The fluid in the seal swirls round at λ times the shaft's speed, which gives it a cross-coupled "
    "stiffness k<sub>xy</sub> = λΩc, growing with the speed.</p>",
    "seal_mass": "<p>The fluid's added mass, on x and y.</p>",
    "theory": "<p>Timoshenko's beams shear, and their sections' turning has inertia (and spins, with its "
    "gyroscopic moment); Euler–Bernoulli's here keep the turning inertia (a Rayleigh beam) but don't shear.</p>",
    "gravity": "<p>A horizontal rotor's weight loads its bearings (an oil film's stiffness depends on it); a "
    "vertical one's doesn't, and its films run centered.</p>",
    "rpm": "<p>The speed the rotor runs at: change it as it runs and it heads there at the ramp's rate. The "
    "modes' table, the gyroscopic matrix, an oil film's coefficients and a seal's cross-coupling follow the speed "
    "now.</p>",
    "ramp": "<p>How fast the speed changes, up or down: slow through a critical, and the whirl has time to build "
    "toward the steady response.</p>",
    "grid": "<p>The spacing parts and cuts snap to.</p>",
    "unbalance": "<p>The disk's unbalance m e: its mass times how far its center of mass is off the shaft's "
    "(1 g·mm = 10⁻⁶ kg·m). A library disk's is 10 µm of its mass.</p>",
    "heavy": "<p>Where the heavy spot is, as an angle from the shaft's keyphasor mark in the direction of spin.</p>",
    "internal": "<p>The shaft's internal damping, as its loss time τ<sub>i</sub> (its material's, or a shrink fit's "
    "slip): τ<sub>i</sub>K<sub>shaft</sub> on the "
    "bending rate in the turning shaft. It damps at rest, but above a critical speed it drives the forward "
    "whirl.</p>",
    "top_rpm": "<p>The top of the speed range the Campbell diagram, its damping and the steady unbalance response "
    "sweep.</p>",
    "probe": "<p>The node whose orbit the Response tab plots against the speed.</p>",
    "matrix": "<p>The matrix the Assembly tab shows, at the speed now.</p>",
}
TABLE_TIP = (
    "<p>The modes at the speed now: each one's damped frequency, its damping ratio and log decrement (negative: it "
    "grows, the rotor is unstable), and whether it whirls with the spin (forward) or against it. Click a row to "
    "set the rotor whirling in it.</p>"
)
ASSEMBLY_TIP = (
    "<p>The global matrix, node by node [x, θx, y, θy]: tinted, the picked part's share. A dot is an exact zero.</p>"
)
FORCES_TIP = (
    "<p>The picked part cut free, seen along the shaft (x right, y up, spinning counterclockwise). A disk: its "
    "unbalance's pull, turning with it (the dot is the heavy spot), the shaft's push on it, the hand's, and their "
    "sum, its mass times its acceleration; its gyroscopic moment listed under them. A bearing or a seal: its "
    "spring's and its damper's push on the shaft (and a magnet's controller's), and their sum. A pedestal: the "
    "bearing's push on it, its support's spring and damper, and their sum, its m a.</p>"
)


TRIALS_TIP = (
    "<p>Rotors to come back to, each showing one idea from the notes; then they're yours to change. Once "
    "you've handled the rotor, some ask you to predict what you'll see first.</p>"
)
RESET_TIP = "<p>Back to t = 0, at rest and still.</p>"

# what each of the side view's tools does, by its name
TOOL_HINTS = {
    "Hand": "Drag a node up or down to push the shaft there, and let go: it rings. Click a node to tap it. The "
    "other tools build; a part moved, added or removed stops the run.",
    "Select": "Click a section or a part to edit it on the left; drag a part along the shaft. Delete removes it.",
    "Split": "Click the shaft to cut its section in two there (each keeps its share of the elements).",
    "Disk": "Pick a disk from the library (or Custom), then click the shaft to put it there.",
    "Bearing": "Pick a kind of bearing, then click the shaft to put one there.",
    "Seal": "Click the shaft to put a seal there.",
}
CANVAS_TIP = (
    "<p>The rotor from the side, its radii stretched to be seen: the shaft's sections, the disks, the bearings "
    "below it (springs, an oil film's housing, a magnet's stator), a pedestal's block under a bearing on one (click "
    "it to pick it), and the seals' teeth. Pick a tool above. As it "
    "runs it bends (magnified), each shaft element shaded by its bending moment (the darker, the nearer the "
    "largest of the last seconds), each bearing's push on it an arrow; the dotted line is its axis at rest.</p>"
)
WHIRL_TIP = (
    "<p>The rotor as it runs, in 3D (magnified): the shaft's center line, each node's orbit over the last "
    "revolutions, the disks, and each bearing's springs up and down and sideways (to the ground and a wall, or to "
    "its pedestal: a block on springs of its own, with an upright the bearing's sideways spring pushes on). Forward "
    "whirl goes round the way the shaft spins (x toward y); backward, against it.</p>"
)


# ------------------------------------------------------------------ the trials' rotors
UNIFORM = pinned_ends(Rotor(uniform(1.0, 0.05, 4, 3)))
STUBBY = pinned_ends(Rotor(uniform(0.5, 0.1, 4, 3)))
QUARTER_DISC = dataclasses.replace(UNIFORM, discs=(DISC_LIBRARY[1].at(0.25),))
FREE = Rotor(uniform(1.0, 0.05, 4, 3))
SPRINGS = Bearing(0.0, kxx=2e7, kyy=2e7, cxx=500.0, cyy=500.0)
OVERHUNG = Rotor(
    (Section(0.6, 0.06, 0.0, STEEL, 6), Section(0.2, 0.06, 0.0, STEEL, 2)),
    discs=(DISC_LIBRARY[4].at(0.8),),
    bearings=(SPRINGS, dataclasses.replace(SPRINGS, z=0.6)),
)
COMPRESSOR = Rotor(
    (
        Section(0.15, 0.06, 0.0, STEEL, 2),
        Section(0.1, 0.08, 0.0, STEEL, 2),
        Section(0.4, 0.1, 0.04, STEEL, 4),
        Section(0.1, 0.08, 0.0, STEEL, 2),
        Section(0.15, 0.06, 0.0, STEEL, 2),
    ),
    discs=(DISC_LIBRARY[3].at(0.35), DISC_LIBRARY[3].at(0.55), DISC_LIBRARY[5].at(0.9)),
    bearings=(
        Bearing(0.2, kxx=5e7, kyy=5e7, cxx=5e3, cyy=5e3),
        Bearing(0.7, kxx=5e7, kyy=5e7, cxx=5e3, cyy=5e3),
    ),
)
FILM = JournalBearing(length=0.03, diameter=0.05, clearance=50e-6, viscosity=0.02, load=0.0)
FILMS = Rotor(
    uniform(1.0, 0.05, 4, 3),
    discs=(DISC_LIBRARY[1].at(0.5),),
    bearings=(Bearing(0.0, BearingKind.FILM, film=FILM), Bearing(1.0, BearingKind.FILM, film=FILM)),
)
MAGNET = MagneticBearing(gap=0.5e-3, bias=2.0, area=6e-4, turns=150, kp=2e4, ki=2e5, kd=20.0)
MAGNETS = Rotor(
    uniform(1.0, 0.05, 4, 3),
    discs=(DISC_LIBRARY[1].at(0.5),),
    bearings=(Bearing(0.0, BearingKind.MAGNET, magnet=MAGNET), Bearing(1.0, BearingKind.MAGNET, magnet=MAGNET)),
    internal=1e-6,
)
SEALED = dataclasses.replace(
    FREE,
    discs=(DISC_LIBRARY[1].at(0.5),),
    bearings=(SPRINGS, dataclasses.replace(SPRINGS, z=1.0)),
    seals=(Seal(0.25, 2e6, 2e3, 0.5),),
)
DAMPED = dataclasses.replace(SPRINGS, cxx=1e4, cyy=1e4)
HEAVY_PEDESTAL = Pedestal(mx=150.0, my=150.0, kx=2.5e7, ky=1.2e8, cx=1e3, cy=1e3)
ON_PEDESTALS = dataclasses.replace(  # the pedestals' swing against the rotor meets 1X at 4275 rpm
    FREE,
    discs=(DISC_LIBRARY[1].at(0.3),),
    bearings=tuple(dataclasses.replace(DAMPED, z=z, pedestal=HEAVY_PEDESTAL) for z in (0.0, 1.0)),
)
INTERNAL = dataclasses.replace(
    UNIFORM,
    discs=(DISC_LIBRARY[1].at(0.5),),
    bearings=(DAMPED, dataclasses.replace(DAMPED, z=1.0)),
    internal=1e-4,
)

# The page opens on this (and Defaults puts it back): the uniform shaft with a 300 mm disk at midspan, its
# unbalance 180 g·mm (about ISO 1940's G 2.5 at 3000 rpm), on springs and dampers sitting in pedestals (60 kg on
# their supports' 10 MN/m sideways and 40 MN/m up), heading for 6000 rpm. Start runs it up through its two first
# criticals, sideways then up, and past the pedestals' own resonance.
OPENING_UNBALANCE = 180e-6  # kg·m
OPENING_PEDESTAL = Pedestal(mx=60.0, my=60.0, kx=1e7, ky=4e7, cx=2e3, cy=2e3)
OPENING_ROTOR = dataclasses.replace(
    UNIFORM,
    discs=(dataclasses.replace(DISC_LIBRARY[1].at(0.5), unbalance=OPENING_UNBALANCE),),
    bearings=tuple(dataclasses.replace(DAMPED, z=z, pedestal=OPENING_PEDESTAL) for z in (0.0, 1.0)),
)
OPENING = BuilderState(
    "",
    "",
    OPENING_ROTOR,
    rpm=6000.0,
    start=Start.REST,
    tab=TAB_RESPONSE,
    picked=("disc", 0),
)

TRIALS = (
    BuilderState(
        "A uniform shaft, pinned",
        "A steel shaft 1 m long and 50 mm across, four sections of three Timoshenko beams, on stiff bearings at "
        "its ends (nearly pinned), still. <then>Every frequency comes twice, 101.25, 401.5 and 891.3 Hz, once whirling "
        "forward and once backward: not spinning, a round shaft can't tell them apart. Euler's pinned beam has "
        "101.56, 406.2 and 914.0 Hz; Euler–Bernoulli beams (Beams, on the left) give 101.48, 405.0 and 908.0. The "
        "sections' turning inertia takes a little off, shear a little more. Pick a row of the modes to set it "
        "swinging in that one, or take the Hand and pluck it.",
        UNIFORM,
        tab=TAB_ASSEMBLY,
        picked=("section", 0),
    ),
    BuilderState(
        "A stubby shaft: Timoshenko",
        "Half a meter long and 100 mm across (L/D = 5), pinned: <then>Timoshenko's beams give 776.3, 2784 and 5506 Hz, "
        "Euler–Bernoulli's (with the rotary inertia) 802.5, 3099 and 6610, Euler's formula 812.4, 3250 and 7312. "
        "Shear softens the higher modes most: the third is a quarter below Euler's. It swings in its third pair.",
        STUBBY,
        mode=4,
        tab=TAB_ASSEMBLY,
        picked=("section", 0),
    ),
    BuilderState(
        "A disk off center",
        "The pinned shaft with a steel disk 300 × 40 mm (22.2 kg) a quarter along, at 3000 rpm. At rest its pairs "
        "are at 62.28, 265.2 and 501.4 Hz; spinning, each splits, backward below and forward above: 60.83 and "
        "63.70, 261.2 and 268.6, 468.2 and 538.2 Hz. The disk tilts as the shaft bends, most in the third mode, "
        "which splits most. <m>G</m> (the Assembly tab) is where it comes from: <m>I<sub>p</sub></m> between the "
        "disk's slopes, and the disk's free body shows the moment it makes.",
        QUARTER_DISC,
        rpm=3000.0,
        mode=1,
        tab=TAB_ASSEMBLY,
        picked=("disc", 0),
        matrix=Matrix.G,
        predict=Prediction(
            "A disk a quarter along the pinned shaft, spinning at 3000 rpm. At rest each mode is a pair at one "
            "frequency. What does the spin do to each pair?",
            (
                "Both whirls rise",
                "The forward whirl rises, the backward one falls",
                "Nothing: the spin does no work",
            ),
            1,
            why=(
                "The gyroscopic moment stiffens the forward whirl but softens the backward one: they split.",
                "",
                "It does no work, but it couples the tilts: I<sub>p</sub>Ω × the tilt rate stiffens one whirl and "
                "softens the other.",
            ),
        ),
    ),
    BuilderState(
        "An overhung fan run up",
        "A titanium fan 500 × 20 mm (17.4 kg) 200 mm past the right-hand bearing of a 60 mm steel shaft, its "
        "unbalance 174 g·mm (10 µm of its mass), run up from rest to 7000 rpm at 500 rpm/s. Its first pair, 79.06 "
        "Hz at rest, splits as it speeds up (the Campbell tab): it meets 1X at 4091 rpm (backward), 5480 rpm "
        "(forward) and 9507 rpm (backward). On the Response tab the run builds its own Bode plot, a dot a "
        "revolution, over the steady curve: the steady orbit peaks at 1003 µm at the forward critical, but run up "
        "at 500 rpm/s it reaches only 635 µm, at 5604 rpm. A sharp critical (amplification factor 116) has no time "
        "to build: slower, at 100 rpm/s, it reaches 881 µm.",
        OVERHUNG,
        rpm=7000.0,
        ramp=500.0,
        start=Start.RUN_UP,
        tab=TAB_RESPONSE,
        picked=("disc", 0),
        predict=Prediction(
            "The fan's criticals are 4091 rpm (backward), 5480 rpm (forward) and 9507 rpm (backward). Run up with "
            "its unbalance, how big is its orbit at the backward ones?",
            (
                "As big as at the forward one",
                "Bigger: the backward whirls are less damped",
                "Tiny: an unbalance turns forward, with the shaft",
            ),
            2,
            why=(
                "An unbalance turns with the shaft, forward. On round bearings it can't drive a backward whirl: 12.5 "
                "µm against 1003.",
                "Damping hardly matters when nothing drives the mode. The unbalance turns forward, and the backward "
                "whirls barely move.",
                "",
            ),
        ),
    ),
    BuilderState(
        "A pedestal resonance",
        "The 300 mm disk at 0.3 m (its unbalance 222 g·mm) on bearings of 20 MN/m and 10 kN·s/m, each in a 150 kg "
        "pedestal on supports of 25 MN/m sideways and 120 MN/m up, lightly damped (1 kN·s/m), running at 4275 rpm. "
        "<then>There the pedestals swinging sideways against the rotor, 71.25 Hz, meet 1X: the pedestal under bearing 1 "
        "whirls 62.7 µm, sideways only, nearly as far as the disk's 81.1 µm, and its free body shows the bearing "
        "and its support pushing it to and fro. The shaft isn't the trouble: set the supports' kx to 50 MN/m and "
        "at this speed the disk's whirl falls to 16.6 µm, the pedestal's to 1.78 µm.",
        ON_PEDESTALS,
        rpm=4275.0,
        start=Start.SPEED,
        tab=TAB_RESPONSE,
        picked=("pedestal", 0),
    ),
    BuilderState(
        "A stepped compressor rotor",
        "Five sections, 60, 80 and 100 mm across, the middle one bored out to 40 mm, with two aluminum impellers "
        "350 × 60 mm (15.6 kg each) between the bearings and a steel coupling hub (7.1 kg) overhung, running at "
        "6000 rpm with their unbalance (156 g·mm on each impeller, 71 on the hub). <then>Its modes at 6000 rpm: 167.8 "
        "and 171.0 Hz, 199.3 and 207.4, 422.5 and 442.9. Its criticals are 9985 rpm (backward), 10308 (forward), "
        "11758 (backward) and 12748 (forward), with amplification factors from 9.2 to 10.3: at 6000 rpm it is "
        "66.4 % below the first, and the first impeller whirls 2.15 µm (35.4 µm at 10308 rpm). On the Assembly "
        "tab, <m>K</m> with the bored section's share tinted: each beam's 8 × 8 adds at its two nodes' "
        "[<m>x</m>, <m>θ<sub>x</sub></m>, <m>y</m>, <m>θ<sub>y</sub></m>], so <m>K</m> is banded.",
        COMPRESSOR,
        rpm=6000.0,
        start=Start.SPEED,
        tab=TAB_CAMPBELL,
        picked=("section", 2),
        grid=0.025,
        top_rpm=15000.0,
    ),
    BuilderState(
        "A seal's swirl",
        "Stiff bearings and an annular seal a quarter along (2 MN/m, 2 kN·s/m, its fluid swirling at half the "
        "shaft's speed). <then>At rest it damps both whirls of the first pair to 4.17 %. At 6000 rpm its cross-coupling, "
        "<m>λΩc</m> = 0.63 MN/m, pushes a forward whirl along and holds a backward one back: forward 0.516 %, "
        "backward 7.74 % (the Campbell tab's lower plot). It swings in the forward one, barely dying away. Past "
        "6845 rpm it grows: the seal drives it. Raise the speed and watch.",
        SEALED,
        rpm=6000.0,
        tab=TAB_CAMPBELL,
        picked=("seal", 0),
    ),
    BuilderState(
        "Internal damping",
        "The 300 mm disk at midspan on bearings of 20 MN/m and 10 kN·s/m, and the shaft's internal damping "
        "<m>τ<sub>i</sub></m> = 100 µs. At rest it damps the first pair to 2.04 % (0.62 % without it). But it "
        "turns with the shaft, resisting the bending rate the shaft feels: at the forward critical, 2947 rpm, a "
        "synchronous whirl doesn't flex the turning shaft at all, and <m>ζ</m> is back to 0.62 %. Above it the "
        "shaft turns faster than it whirls, and its internal damping drags the whirl on round: unstable from 4245 "
        "rpm, 1.44 × the critical. It swings forward at 3000 rpm; set the speed past the onset and tap it. Double "
        "<m>τ<sub>i</sub></m> and the onset falls to 3596 rpm; more damping in the bearings raises it.",
        INTERNAL,
        rpm=3000.0,
        mode=1,
        tab=TAB_CAMPBELL,
        top_rpm=8000.0,
        predict=Prediction(
            "The shaft's internal damping damps every mode at rest. What does it do to the forward whirl above the "
            "first critical speed?",
            (
                "Damps it more",
                "Nothing",
                "Drives it: past some speed the whirl grows",
            ),
            2,
            why=(
                "It does at rest. But it turns with the shaft: above the critical the shaft turns faster than it "
                "whirls, and the internal damping drags the whirl on round.",
                "At the critical a synchronous whirl doesn't flex the shaft, so there it does nothing. Above it, it "
                "drives the whirl: unstable from 4245 rpm.",
                "",
            ),
        ),
    ),
)


def first_mode(rotor: Rotor, rpm: float, forward: bool | None = None) -> tuple[float, float]:
    """(f in Hz, ζ) of the rotor's slowest mode at `rpm` (its slowest forward or backward one if asked)."""
    m = modes(assemble(rotor), rpm * RPM)
    pick_ = np.ones(m.hz.size, dtype=bool) if forward is None else (m.whirl > 0) == forward
    i = int(np.argmax(pick_))
    return float(m.hz[i]), float(m.zeta[i])


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _section_inertia(rng: np.random.Generator) -> Question:
    outer = pick(rng, (40.0, 50.0, 60.0, 80.0, 100.0))
    inner = round(pick(rng, (0.0, 0.25, 0.5, 0.6)) * outer)
    s = Section(1.0, outer / 1000, inner / 1000)
    bore = f" with a {sig(inner, 6)} mm bore" if inner else ", solid"
    return Question(
        f"A shaft section {sig(outer, 6)} mm across{bore}. What is its diametral second moment of area I, the one in "
        "its bending stiffness EI, in cm⁴?",
        s.inertia * 1e8,
        f"I = π(D⁴ − d⁴)/64 = π({sig(outer / 10, 6)}⁴ − {sig(inner / 10, 6)}⁴)/64 = {number(s.inertia * 1e8, 4)} cm⁴ (D and d "
        "in cm). Its polar moment, about the spin axis, is twice that.",
        unit="cm⁴",
    )


def _disc_inertia(rng: np.random.Generator) -> Question:
    diameter = pick(rng, (200.0, 250.0, 300.0, 400.0))
    thickness = pick(rng, (20.0, 30.0, 40.0, 50.0))
    d = solid_disc(0.0, STEEL, diameter / 1000, thickness / 1000)
    return Question(
        f"A solid steel disk (7850 kg/m³) {sig(diameter, 6)} mm across and {sig(thickness, 6)} mm thick. What is "
        "its polar moment of inertia I<sub>p</sub>, about the spin axis?",
        d.ip,
        f"m = ρπR²t = {number(d.mass, 4)} kg, and I<sub>p</sub> = mR²/2 = {number(d.ip, 4)} kg·m². Its diametral "
        f"I<sub>d</sub> = m(3R² + t²)/12 = {number(d.id, 4)} kg·m², about half: a thin disk has I<sub>p</sub> ≈ "
        "2I<sub>d</sub>.",
        unit="kg·m²",
    )


def _spin_split(rng: np.random.Generator) -> Question:
    rpm = pick(rng, (3000.0, 6000.0, 10000.0))
    return Question(
        f"The disk a quarter of the way along the pinned shaft (Things to try: <i>A disk off center</i>) spins "
        f"at {sig(rpm, 6)} rpm. At rest each mode is a pair at one frequency. What does the spin do to the pair?",
        0,
        "The disk tilts as the shaft bends, and a tilting, spinning disk has a gyroscopic moment I<sub>p</sub>Ω "
        "× its tilt rate: it stiffens the forward whirl (its frequency rises) and softens the backward one (it "
        "falls). The higher modes, which tilt the disk more, split more.",
        choices=(
            "The forward whirl rises, the backward one falls",
            "Both rise",
            "Both fall",
            "Nothing: the spin does no work",
        ),
        why=(
            "",
            "The gyroscopic moment stiffens the forward whirl but softens the backward one: they split, one up and "
            "one down.",
            "The gyroscopic moment stiffens the forward whirl but softens the backward one: they split, one up and "
            "one down.",
            "It does no work, but it couples the tilts: the moment I<sub>p</sub>Ω × tilt rate stiffens one whirl "
            "and softens the other.",
        ),
        setup=dict(rotor=QUARTER_DISC, rpm=rpm, picked=("disc", 0)),
        predict=True,
    )


def _hollow(rng: np.random.Generator) -> Question:
    outer = pick(rng, (40.0, 50.0, 60.0))
    ratio = pick(rng, (0.4, 0.5, 0.6, 0.7))
    inner = round(ratio * outer)
    solid = pinned_ends(Rotor(uniform(1.0, outer / 1000, 4, 3), theory=Theory.RAYLEIGH))
    bored = tuple(dataclasses.replace(s, inner=inner / 1000) for s in solid.sections)
    hollow = dataclasses.replace(solid, sections=bored)
    f0, _ = first_mode(solid, 0.0)
    f1, _ = first_mode(hollow, 0.0)
    return Question(
        f"A steel shaft 1 m long and {sig(outer, 6)} mm across, pinned at its ends (Euler–Bernoulli beams), has its "
        f"first mode at {number(f0, 4)} Hz. Bore it out to {sig(inner, 6)} mm (d/D = {sig(ratio, 6)}). Where is its "
        "first mode now?",
        f1,
        f"f ∝ √(EI/ρA), and I/A = (D² + d²)/16: so f rises by √(1 + (d/D)²) = {number(f1 / f0, 4)}, to "
        f"{number(f1, 4)} Hz. Boring out loses mass faster than stiffness: the material near the center bends "
        "little.",
        unit="Hz",
        setup=dict(rotor=hollow, picked=("section", 0)),
    )


def _nutation(rng: np.random.Generator) -> Question:
    rpm = pick(rng, (1500.0, 3000.0, 6000.0))
    length = pick(rng, (0.5, 1.0))
    diameter = pick(rng, (50.0, 80.0, 100.0))
    rotor = Rotor(uniform(length, diameter / 1000, 4, 3))
    m = modes(assemble(rotor), rpm * RPM)
    f = float(m.hz[0])
    ratio = 1.5 * (diameter / 1000) ** 2 / length**2
    return Question(
        f"A free steel shaft (no bearings), {sig(length, 6)} m long and {sig(diameter, 6)} mm across, spins at "
        f"{sig(rpm, 6)} rpm. Its slowest mode is a slow forward whirl of the whole shaft, wobbling as a rigid "
        "body: its nutation. At what frequency?",
        f,
        f"A free rigid body's nutation is at I<sub>p</sub>Ω/I<sub>d</sub>. For a slender shaft I<sub>p</sub> = mD²/8 "
        f"and I<sub>d</sub> = mL²/12, so I<sub>p</sub>/I<sub>d</sub> = 1.5D²/L² = {number(ratio, 3)}: at "
        f"{sig(rpm / 60, 6)} rev/s that is {number(ratio * rpm / 60, 3)} Hz (the model, which bends a little "
        f"too: {number(f, 4)} Hz).",
        unit="Hz",
        tolerance=0.03,
        setup=dict(rotor=rotor, rpm=rpm),
    )


def _spec_stiffen(rng: np.random.Generator) -> Question:
    rpm = 3000.0
    target = pick(rng, (70.0, 75.0, 80.0))
    start = QUARTER_DISC
    disc = start.discs[0]

    def goal(t: BuilderState) -> tuple[Requirement, ...]:
        try:
            f, _ = first_mode(t.rotor, rpm, forward=None)
        except RotorError:
            f = 0.0
        d = t.rotor.discs[0] if t.rotor.discs else Disc(0.0, 0.0, 0.0, 0.0)
        return (
            at_least("the first mode at 3000 rpm", f, target, "Hz"),
            kept("the shaft's length", t.rotor.length, start.length, "m"),
            kept("the disk's mass", d.mass, disc.mass, "kg"),
            kept("the speed", t.rpm, rpm, "rpm"),
        )

    design = dataclasses.replace(start, sections=uniform(1.0, 0.06, 4, 3))
    return Question(
        f"The pinned shaft with a 300 mm disk a quarter along has its first mode at "
        f"{number(first_mode(start, rpm)[0], 4)} Hz at {sig(rpm, 6)} rpm. Raise it to {sig(target, 6)} Hz or more "
        "without changing the shaft's length or the disk (thicken the shaft: Select a section, then its "
        "diameter on the left).",
        0,
        "The frequency goes as √(k/m), and the shaft's k as D⁴ while its mass goes as D²: a 60 mm shaft gives "
        f"{number(first_mode(design, rpm)[0], 4)} Hz.",
        setup=dict(rotor=start, rpm=rpm, picked=("section", 0)),
        goal=goal,
        design=dict(rotor=design, rpm=rpm, picked=("section", 0)),
    )


def _log_dec(rng: np.random.Generator) -> Question:
    zeta = pick(rng, (0.5, 1.0, 2.0, 5.0, 10.0, 20.0))
    z = zeta / 100
    delta = TWO_PI * z / math.sqrt(1 - z * z)
    return Question(
        f"A rotor's least damped mode has ζ = {sig(zeta, 6)} %. What is its logarithmic decrement δ, the ln of the ratio "
        "of one swing's peak to the next, which API 684 asks to be 0.1 or more?",
        delta,
        f"δ = 2πζ/√(1 − ζ²) = {number(delta, 4)}, about 2πζ while ζ is small. δ = 0.1 is ζ = 1.6 %.",
        setup=dict(rotor=SEALED, rpm=6000.0, tab=TAB_CAMPBELL),
    )


def _critical_speed(rng: np.random.Generator) -> Question:
    diameter = pick(rng, (40.0, 50.0, 60.0))
    kind = int(pick(rng, (0, 1, 2)))
    rotor = pinned_ends(Rotor(uniform(1.0, diameter / 1000, 4, 3), discs=(DISC_LIBRARY[kind].at(0.5),)))
    a = assemble(rotor)
    f0 = float(modes(a, 0.0).hz[0])
    top = 1.5 * 60 * f0
    first = next(c for c in sweep(a, top, n_speeds=25).criticals if c.forward)
    return Question(
        f"A {sig(diameter, 6)} mm steel shaft 1 m long, pinned at its ends, carries a "
        f"{DISC_LIBRARY[kind].name.lower()} at midspan. At rest its first pair of modes is at {number(f0, 4)} Hz. "
        "At what speed is its first forward critical speed, where unbalance drives it?",
        first.rpm,
        f"At a critical the whirl's frequency is the shaft's, the rpm over 60. A disk at midspan doesn't tilt in the "
        f"first mode, so its gyroscopic moment hardly moves it: the critical ≈ 60 × {number(f0, 4)} = {number(60 * f0, 4)} rpm "
        f"(the Campbell diagram's crossing: {number(first.rpm, 4)} rpm, the shaft's own sections tilting a "
        "little).",
        unit="rpm",
        setup=dict(rotor=rotor, rpm=first.rpm, tab=TAB_CAMPBELL, top_rpm=round(top, -2)),
    )


def _pedestal_series(rng: np.random.Generator) -> Question:
    bearing = pick(rng, (10.0, 20.0, 50.0))
    support = pick(rng, (5.0, 10.0, 20.0, 40.0))
    k = 1 / (1 / bearing + 1 / support)
    ped = dataclasses.replace(OPENING_PEDESTAL, kx=support * 1e6)
    bearings = tuple(dataclasses.replace(b, kxx=bearing * 1e6, pedestal=ped) for b in OPENING_ROTOR.bearings)
    return Question(
        f"A bearing of {sig(bearing, 6)} MN/m sideways sits in a pedestal whose support to the ground is "
        f"{sig(support, 6)} MN/m sideways. Leaving the pedestal's mass out, how stiff is the shaft held sideways "
        "there, in MN/m?",
        k,
        f"The shaft's push goes through the bearing, then the support: two springs in series, so their flexibilities "
        f"add: 1/k = 1/{sig(bearing, 6)} + 1/{sig(support, 6)}, k = {number(k, 4)} MN/m, softer than either. The "
        "pedestal's mass, moving with it, lowers the critical further.",
        unit="MN/m",
        setup=dict(rotor=dataclasses.replace(OPENING_ROTOR, bearings=bearings), picked=("pedestal", 0)),
    )


def _backward(rng: np.random.Generator) -> Question:
    return Question(
        "The overhung fan on round bearings has criticals at 4091 rpm (backward), 5480 rpm (forward) and 9507 "
        "rpm (backward). Running up through them with its unbalance, how big is its orbit at the backward ones?",
        1,
        "The unbalance turns with the shaft, forward, so on round bearings it does no work on a backward whirl: "
        "1003 µm at 5480 rpm, but 12.5 and 13.7 µm at 4091 and 9507 rpm, only the forward branch's tail. On "
        "anisotropic bearings the modes are ellipses, part forward and part backward, and a backward critical "
        "does respond.",
        choices=(
            "As big as at the forward one",
            "Tiny: the unbalance can't drive a backward whirl",
            "Infinite: the backward branch has no damping",
            "Zero exactly, at any bearings",
        ),
        why=(
            "The unbalance turns with the shaft, forward: on round bearings it does no work on a backward whirl.",
            "",
            "The unbalance does no work on a backward whirl on round bearings, so it barely moves it: 12.5 and 13.7 "
            "µm, only the forward branch's tail.",
            "On anisotropic bearings the modes are ellipses, part forward, and a backward critical does respond; on "
            "round ones what's left is the forward branch's tail.",
        ),
        setup=dict(rotor=OVERHUNG, rpm=4091.0, start=Start.SPEED, tab=TAB_RESPONSE, picked=("disc", 0)),
        predict=True,
    )


def _internal(rng: np.random.Generator) -> Question:
    return Question(
        "A shaft's internal damping (its material's, or a shrink fit's slip) damps every mode of the rotor at "
        "rest. What does it do to the forward whirl above the first critical speed?",
        2,
        "It turns with the shaft and resists the bending rate the shaft feels, the whirl's less the spin's. "
        "Below the critical the whirl outruns the shaft and it damps; at the critical the whirl is synchronous "
        "and it does nothing; above, the shaft outruns the whirl and it drags it on round, feeding it. With "
        "damping in the bearings the onset comes a little above the critical (here 4245 rpm, 1.44 × 2947).",
        choices=(
            "Damps it more, the faster it spins",
            "Nothing: damping can't drive",
            "Drives it: past some speed above the critical the whirl grows",
            "Stiffens it, like the gyroscopic moment",
        ),
        why=(
            "It resists the bending rate the shaft feels, the whirl's less the spin's: above the critical the shaft "
            "outruns the whirl, and it drags the whirl on.",
            "Damping that turns with the shaft can drive a whirl the shaft outruns: past the critical it feeds it.",
            "",
            "The gyroscopic moment stiffens; internal damping is a force on the bending rate, which feeds the whirl "
            "above the critical.",
        ),
        setup=dict(rotor=INTERNAL, rpm=3000.0, tab=TAB_CAMPBELL, top_rpm=8000.0),
        predict=True,
    )


def _swirl_brake_spec(rng: np.random.Generator) -> Question:
    target = pick(rng, (8000.0, 9000.0, 10000.0))
    start = SEALED
    seal = start.seals[0]

    def goal(t: BuilderState) -> tuple[Requirement, ...]:
        s = t.rotor.seals[0] if t.rotor.seals else Seal(0.0, 0.0, 0.0, 0.0)
        try:
            onset = sweep(assemble(t.rotor), target, n_speeds=41).onset
        except RotorError:
            onset = 0.0
        return (
            at_least("the speed it stays stable to", target if onset is None else onset, target, "rpm"),
            kept("the seal's stiffness", s.k / 1e6, seal.k / 1e6, "MN/m"),
            kept("the seal's damping", s.c / 1e3, seal.c / 1e3, "kN·s/m"),
        )

    design = dataclasses.replace(start, seals=(dataclasses.replace(seal, swirl=0.1),))
    return Question(
        f"The rotor with a seal (Things to try: <i>A seal's swirl</i>) grows unstable at 6845 rpm, its fluid "
        f"swirling at half the shaft's speed. Keep it stable to {sig(target, 6)} rpm without changing the seal's "
        "stiffness or damping (select the seal; the Campbell tab's lower plot shows the onset).",
        0,
        "The seal drives the forward whirl through k<sub>xy</sub> = λΩc: cut the swirl and the drive goes with it. "
        "A <b>swirl brake</b> (vanes at the seal's inlet) does that: at λ = 0.1 it is stable throughout. More "
        "damping in the bearings works too.",
        setup=dict(rotor=start, rpm=6000.0, tab=TAB_CAMPBELL, picked=("seal", 0), top_rpm=target),
        goal=goal,
        design=dict(rotor=design, rpm=6000.0, tab=TAB_CAMPBELL, picked=("seal", 0), top_rpm=target),
    )


PROBLEMS = tuple(
    Problem(key, title, "rotor_builder_page", f"See {page_link('rotor_builder_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("section-inertia", "A shaft section's I", "elements", "The shaft's elements", _section_inertia),
        ("disc-inertia", "A disk's polar inertia", "discs", "Disks", _disc_inertia),
        ("spin-split", "Predict: spin a disk", "gyroscopics", "Gyroscopic moments", _spin_split),
        ("hollow", "A hollow shaft", "elements", "The shaft's elements", _hollow),
        ("nutation", "A free shaft's nutation", "gyroscopics", "Gyroscopic moments", _nutation),
        ("stiffen-spec", "Spec: raise the first mode", "modes", "Modes at a speed", _spec_stiffen),
        ("log-dec", "The log decrement", "stability", "Stability", _log_dec),
        ("critical", "A critical speed", "campbell", "The Campbell diagram", _critical_speed),
        ("backward", "Predict: a backward critical", "unbalance", "The unbalance response", _backward),
        ("pedestal-series", "A bearing in a pedestal", "pedestals", "Pedestals", _pedestal_series),
        ("internal", "Predict: internal damping", "internal", "Internal damping", _internal),
        ("swirl-brake", "Spec: a swirl brake", "stability", "Stability", _swirl_brake_spec),
    )
)


NOTES_HTML = load_notes("rotor_builder", trials=trials_html(TRIALS), figures=rotor_builder_figures.FIGURES)
