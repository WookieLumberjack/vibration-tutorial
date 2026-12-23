"""The Torsional vibration page's Things to try, practice problems and notes (#478 Phase 5): its state (Defaults,
trials and problems share it), the motors each train runs on, the eight trials, and the problems, each worked from
its printed numbers with core/torsional.py; `NOTES_HTML`, the Theory, gathered without Qt.

`TorsionalPage.apply_trial` applies a trial; the page re-exports `TRIALS` and `PROBLEMS`, where the practice window
and the Theory tab look for them. `tests/numbers/test_numbers_torsional.py` checks the trials' numbers,
`tests/test_practice.py` the problems.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass

import numpy as np

from ..core.practice import (
    Prediction,
    Problem,
    Question,
    Requirement,
    at_least,
    at_most,
    kept,
    number,
    pick,
    rounded,
)
from ..core.torsional import (
    FAN,
    PRESETS,
    TWO_PI,
    Disc,
    DriveTrain,
    Shaft,
    TorsionalPreset,
    criticals,
    separation,
    two_inertia_hz,
)
from ..core.torsional_startup import COMPRESSOR_START, FAN_START, Motor, MotorKind
from ..view_models.text import number as sig
from . import torsional_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TAB_CRITICALS, TAB_MODES, TAB_THEORY = range(3)
PLAYBACK = (0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0)
REAL_TIME = PLAYBACK.index(1.0)
MARGIN = 10.0  # % either side of the running speed a critical should stay out of (API 617's 10 %)
MOTOR_KINDS = (MotorKind.DRIVE, MotorKind.INDUCTION, MotorKind.SYNCHRONOUS)
MOTOR_NAMES = {
    MotorKind.DRIVE: "A drive, set to a speed",
    MotorKind.INDUCTION: "Induction, direct on line",
    MotorKind.SYNCHRONOUS: "Synchronous, started on its cage",
}
FAN_NAME, COMPRESSOR_NAME, GENSET_NAME = (p.name for p in PRESETS)


TIPS = {  # the page's controls' tips (the boxes' are view_models.torsional.TIPS)
    "preset": "<p>A drive train: a motor and a fan on a coupling; a motor driving a compressor through a gearbox; a "
    "six-cylinder diesel and its generator. Changing it starts again, held until Start.</p>",
    "motor": "<p>What turns the train: a drive (a variable-frequency supply) that runs it up to the speed set and "
    "holds it there; an induction motor switched straight on to the line; or a synchronous motor started on its "
    "cage, pulled into step by its field. Changing it starts again.</p>",
    "speed": "<p>The speed the drive runs the motor at; it ramps there at 200 rpm a second. Change it as it runs to "
    "run up, dwell or coast down.</p>",
    "element": "<p>The disk or shaft to change: or press it in the drawing.</p>",
    "add": "<p>Add a copy of the picked disk after it, on a copy of its shaft. It starts again.</p>",
    "remove": "<p>Take the picked disk away with its shaft. It starts again.</p>",
    "order": "<p>One of the excitation's orders: a torque on that disk pulsing that many times a turn (a "
    "misaligned coupling's 2×, an engine's firing).</p>",
    "amplitude": "<p>The picked order's torque amplitude. It changes as it runs.</p>",
    "theory": "<p>Draw the train's modes (flat lines), the orders (lines through the origin) and where they cross, "
    "and the steady response the measured points should lie on.</p>",
}
INTERFERENCE_TIP = (
    "<p>The interference (Campbell) diagram, built as it runs: each point an order's swing in the picked shaft, "
    "measured at the speed it ran and the order's frequency there, larger the bigger the swing. The band is "
    f"±{sig(MARGIN, 2)} % round the running speed, the line the speed now. <i>Show the theory</i> adds the modes "
    "(flat: they don't change with speed), the orders' lines and where they cross: the critical speeds.</p>"
)
RESPONSE_TIP = (
    "<p>The picked shaft's swing at each order against the motor's speed: your measured points, and with the "
    "theory, the steady response, the motor and the load counted as the dampers they are.</p>"
)
STRIP_TIP = (
    "<p>The picked shaft's torque as it runs, each millisecond's highest and lowest shaded (a tooth-pass's "
    "kilohertz fills the band) and the line through their middle, each change marked.</p>"
)
SHAPES_TIP = (
    "<p>Each mode's swing at each disk, referred to the motor's shaft (θ / speed ratio, so the whole train turning "
    "would be flat), largest +1. A shaft the curve crosses zero over holds a node, and twists.</p>"
)
HOLZER_TIP = (
    "<p>Holzer's walk: swing the motor's disk by 1 at a frequency, and walk out along the train, each disk adding "
    "J ω² θ to the torque the next shaft carries, which twists it. What's left past the last disk, over the whole "
    "train's J ω², is plotted: it's zero at a natural frequency. Walk at a few frequencies and close in on a zero; "
    "<i>Show the curve</i> draws the whole of it.</p>"
)
FORCES_TIP = (
    "<p>The picked disk cut free, seen end on: the torques on it as arcs (the shafts' either side, the motor's or "
    "the load's, the pulsing torque, its damper's, your hand's), which add up to J θ̈.</p>"
)


@dataclass(frozen=True)
class Drive:
    """What a train runs on: its motor's breakdown torque (a drive's or an induction motor's; a synchronous motor's
    cage), and the load on its last disk at the motor's rated speed (N·m, referred)."""

    breakdown: float
    load: float


DRIVES = {
    FAN_NAME: Drive(FAN_START.motor.breakdown, FAN_START.load),
    COMPRESSOR_NAME: Drive(COMPRESSOR_START.motor.breakdown, COMPRESSOR_START.load),
    GENSET_NAME: Drive(4000.0, 1000.0),  # the engine's governor, a gentle curve: 3× met at its critical
}


def motor_for(preset: str, kind: MotorKind) -> Motor:
    """The motor a train runs on: a 4-pole one on 50 Hz, its breakdown the train's (`DRIVES`); direct on line
    with the fan's switch-on torque in proportion, synchronous with the compressor's poles and field."""
    b = DRIVES[preset].breakdown
    if kind is MotorKind.DRIVE:
        return Motor(MotorKind.DRIVE, 50.0, 2, b, 0.2)
    if kind is MotorKind.INDUCTION:
        f = FAN_START.motor
        return dataclasses.replace(f, breakdown=b, transient=f.transient * b / f.breakdown)
    c = COMPRESSOR_START.motor
    s = b / c.breakdown
    return dataclasses.replace(c, breakdown=b, pulsating=c.pulsating * s, field=c.field * s)


def _preset(name: str) -> TorsionalPreset:
    return next((p for p in PRESETS if p.name == name), PRESETS[0])


def _quiet(train: DriveTrain) -> DriveTrain:
    """The train with its excitation's harmonics at zero (nothing pulsing)."""
    exc = train.excitation
    assert exc is not None, "every preset has one"
    return train.with_(excitation=dataclasses.replace(exc, harmonics=tuple((o, 0.0) for o, _ in exc.harmonics)))


@dataclass(frozen=True)
class TorsionalTrial:
    """The page's state, and a trial: the train (a preset's, or `train` if given), its motor and the speed a
    drive is set to, the element picked (2i a disk, 2i + 1 the link after it), the order picked, the playback,
    the tab, and whether the theory shows."""

    name: str = ""
    note: str = ""
    preset: str = FAN_NAME
    train: DriveTrain | None = None
    motor: MotorKind = MotorKind.DRIVE
    rpm: float = 1480.0  # a drive's set speed: the running speed
    element: int = 1
    harmonic: int = 0
    playback: int = REAL_TIME  # index into PLAYBACK
    tab: int = TAB_CRITICALS
    theory: bool = False
    predict: Prediction | None = None  # asked once the reader has played (Things to try)

    def drive_train(self) -> DriveTrain:
        return self.train if self.train is not None else _preset(self.preset).train

    def running_rpm(self) -> float:
        """The speed it runs at: a drive's set speed; on the line, its synchronous speed (an induction motor a
        slip below)."""
        return self.rpm if self.motor is MotorKind.DRIVE else self.drive_motor().sync_speed * 60.0 / TWO_PI

    def drive_motor(self) -> Motor:
        return motor_for(self.preset, self.motor)

    @property
    def load(self) -> float:
        return DRIVES[self.preset].load

    def top_rpm(self) -> float:
        """The speeds the Criticals tab shows: the preset's range, and past the running speed."""
        return max(_preset(self.preset).top_rpm, 1.25 * self.running_rpm())


PRACTICE_SETUP = TorsionalTrial  # what a practice problem's setup and the page's practice_state are

TRIALS = (
    TorsionalTrial(
        "Twist it by hand",
        "The motor and fan run at 1480 rpm with nothing pulsing. Drag the fan's disk up or down to twist it against "
        "the motor, and let go: the coupling rings at the train's one mode, 52.3 Hz, the fan swinging a fifth as far "
        "as the motor and the other way (the Modes tab's shape), and dies away in a few swings. Its <m>ζ</m> is "
        "0.076, most of it the motor's: its torque falls as it speeds up, a damper on its disk. The coupling's "
        "own gives 0.018.",
        train=_quiet(FAN),
        element=2,
        playback=PLAYBACK.index(0.02),
        tab=TAB_MODES,
        predict=Prediction(
            "The fan made twice as heavy, 20 kg·m² instead of 10. Twisted and let go, how does it ring?",
            ("A little slower", "About half as fast", "Faster", "Just the same"),
            0,
            why=(
                "",
                "The motor, at 2 kg·m², is the light one, and it does most of the swinging: doubling the fan only "
                "takes 52.3 Hz to 50.1 Hz.",
                "More inertia on the same spring is slower, never faster: 52.3 Hz to 50.1 Hz.",
                "The fan swings in the mode too, if less than the motor: heavier, it rings a little slower, at "
                "50.1 Hz.",
            ),
        ),
    ),
    TorsionalTrial(
        "Run up through a critical",
        "Set to 1800 rpm, the drive runs the train up at 200 rpm a second, and the Criticals tab traces the "
        "misalignment's 2× as it goes: each point the coupling's swing at that order, at the speed and frequency it "
        "was measured. It peaks where 2× crosses the 52.3 Hz mode, at 1569 rpm (a little after, running up), at "
        "about 61 N·m, two and a half times its swing at 1800. <i>Show the theory</i> draws the mode and the order "
        "line crossing there.",
        theory=False,
        rpm=1800.0,
        predict=Prediction(
            "The coupling made four times softer. Where would its 2× swing peak on the way up?",
            ("At half the speed, about 785 rpm", "At a quarter of it", "At the same speed", "At twice the speed"),
            0,
            ordered=False,
            why=(
                "",
                "The frequency goes as √k: a quarter of the stiffness halves it, 52.3 to 26.2 Hz, met by 2× at 785 rpm.",
                "The critical is where 2× meets the mode, and a softer coupling lowers the mode: 26.2 Hz, at 785 rpm.",
                "Softer is lower, never higher: the mode falls to 26.2 Hz, and 2× meets it at 785 rpm.",
            ),
        ),
    ),
    TorsionalTrial(
        "A softer coupling, as it runs",
        "At 1480 rpm the misalignment's 2×, 49.3 Hz, sits just under the 52.3 Hz mode, and the coupling swings "
        "±47 N·m. Halve its stiffness as it runs, 180 to 90 kN·m/rad: the mode falls to 37.0 Hz, below the 2×, and "
        "the swing drops to ±10 N·m, the running speed now above its critical (passed at 1110 rpm). The trace "
        "keeps what came before, the change marked.",
        element=1,
    ),
    TorsionalTrial(
        "Direct on line",
        "Switched straight on to the line, the motor gives a switch-on torque at the line's 50 Hz, just under the "
        "coupling's 52.3 Hz, and the coupling's torque peaks at 6.0 kN·m in the first 0.07 s, 10 times the "
        "580 N·m it carries once running at 1444 rpm. The strip chart shows the coupling's torque; run it at "
        "1/20 to watch the first tenth of a second.",
        motor=MotorKind.INDUCTION,
        playback=PLAYBACK.index(0.05),
        predict=Prediction(
            "A softer coupling, 120 kN·m/rad, puts the mode at 42.7 Hz, further from the line's 50 Hz. Started on "
            "the line, how does its first peak compare?",
            ("Smaller", "Larger", "The same"),
            0,
            ordered=True,
            why=(
                "",
                "Further from 50 Hz, the switch-on torque rings it less: 7.0 times its running torque, not 10.",
                "The peak is a resonance's: further from the line's frequency, it's 7.0 times, not 10.",
            ),
        ),
    ),
    TorsionalTrial(
        "Damping at a critical",
        "Held at 1569 rpm, where 2× meets the mode, the coupling swings ±56 N·m: 6.8 times the 8.33 N·m it carries "
        "slowly (the motor's share of the 50 N·m on the fan), close to 1/2<m>ζ</m> = 6.7 with <m>ζ</m> = 0.075. "
        "The coupling's own damping gives only 0.018: the rest is the motor's. Double the coupling's damping as it "
        "runs, 20 to 40 N·m·s/rad: <m>ζ</m> = 0.093, and the swing falls to ±45 N·m.",
        rpm=1569.0,
        element=1,
        theory=True,
    ),
    TorsionalTrial(
        "The gears' own mode",
        "The bull gear's 120 teeth pass at 120× the motor's speed, and at 1344 rpm that meets the mesh's own "
        "2688 Hz mode: the gears bounce on their teeth. The mesh swings ±7.1 kN·m on the bull gear though it "
        "carries 2.0 kN·m steadily, while the couplings hardly notice. The Modes tab shows that mode, the gears "
        "swinging against each other.",
        preset=COMPRESSOR_NAME,
        rpm=1344.0,
        element=3,
        harmonic=0,
        tab=TAB_MODES,
        predict=Prediction(
            "If the mesh were made rigid, the two gears one inertia, what would the train's two lower modes, 38.9 "
            "and 83.1 Hz, do?",
            ("Barely move", "Rise a lot", "Fall a lot", "Disappear"),
            0,
            why=(
                "",
                "They twist the soft couplings, not the teeth: a rigid mesh barely stiffens them (under 0.1 %).",
                "Merging the gears keeps their inertia, referred by n²: the coupling modes move under 0.1 %.",
                "Only the mesh's own mode, at 2688 Hz, goes; the lower two hardly twist the teeth.",
            ),
        ),
    ),
    TorsionalTrial(
        "A synchronous start",
        "A synchronous motor starts on its cage, and its poles' torque pulses at twice the slip frequency: 100 Hz "
        "at rest, down to nothing at 1500 rpm. On the way up it passes mode 2 (83.1 Hz) at 254 rpm and mode 1 "
        "(38.9 Hz) at 916 rpm, and the low-speed coupling's torque peaks at about 11.5 kN·m just after the second. "
        "Near synchronism the field pulls it into step.",
        preset=COMPRESSOR_NAME,
        motor=MotorKind.SYNCHRONOUS,
        playback=PLAYBACK.index(0.25),
    ),
    TorsionalTrial(
        "The diesel's firing",
        "A six-cylinder four-stroke fires three times a turn, and its torque has 3× and 6× orders. Set to 600 rpm, "
        "it runs up through the flexible coupling's 18.9 Hz mode, met by 6× at 189 rpm and by 3× at 378: the "
        "coupling's 3× swing peaks at about 7 kN·m just after 378 rpm, six times its swing at 600. A generator "
        "set runs at 1500 rpm, above both, so it passes them on every start.",
        preset=GENSET_NAME,
        rpm=600.0,
        element=15,
        predict=Prediction(
            "The flexible coupling made four times stiffer, 400 kN·m/rad. Where would 3× meet its mode now?",
            ("At about twice the speed", "At four times the speed", "At the same speed", "At half the speed"),
            0,
            why=(
                "",
                "The frequency goes as √k: four times stiffer is about twice, 18.9 to 37.4 Hz, met by 3× at 748 rpm.",
                "Stiffer raises the mode, and so the speed 3× meets it at: 37.4 Hz, at 748 rpm.",
                "Stiffer is higher, never lower: the mode rises to 37.4 Hz, met by 3× at 748 rpm.",
            ),
        ),
    ),
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
def _fan(j1: float, j2: float, k: float) -> DriveTrain:
    """The fan preset's train with its inertias and coupling changed."""
    t = FAN.with_disc(0, Disc("Motor", j1)).with_disc(1, Disc("Fan", j2, FAN.discs[1].damping))
    return t.with_link(0, Shaft(k, FAN.links[0].damping, "Coupling"))


def _two_discs(rng: np.random.Generator) -> Question:
    j1, j2 = pick(rng, (0.5, 1, 2, 4)), pick(rng, (5, 10, 20, 50))
    k = pick(rng, (20, 50, 100, 200, 500))  # kN·m/rad
    f = two_inertia_hz(j1, j2, 1000 * k)
    return Question(
        f"A {sig(j1, 6)} kg·m² motor drives a {sig(j2, 6)} kg·m² fan through a coupling of {sig(k, 6)} kN·m/rad. At "
        "what frequency does the train twist?",
        f,
        f"Two disks on one shaft: f = √(k (J₁ + J₂) / J₁J₂) / 2π = √({sig(k, 6)}×10³ × {sig(j1 + j2, 6)} / "
        f"{sig(j1 * j2, 6)}) / 2π = {number(TWO_PI * f)}/2π = {number(f)} Hz. (The train's other mode is the whole of "
        "it turning, at 0 Hz.)",
        unit="Hz",
        setup=dict(train=_fan(j1, j2, 1000 * k), tab=TAB_MODES, element=2),
    )


def _shaft_stiffness(rng: np.random.Generator) -> Question:
    d, length = pick(rng, (30, 50, 80, 100)), pick(rng, (0.5, 1, 2))
    J = math.pi * (d / 1000) ** 4 / 32
    k = 80e9 * J / length
    return Question(
        f"A solid steel shaft (G = 80 GPa) {sig(d, 6)} mm across and {sig(length, 6)} m long. What is its torsional "
        "stiffness?",
        k / 1000,
        f"J = πd⁴/32 = {number(J * 1e8)}×10⁻⁸ m⁴, so k = GJ/L = 80×10⁹ × {number(J * 1e8)}×10⁻⁸ / {sig(length, 6)} = "
        f"{number(k / 1000)} kN·m/rad. It goes as d⁴: twice as thick is 16 times as stiff.",
        unit="kN·m/rad",
    )


def _referred(rng: np.random.Generator) -> Question:
    z_in, z_out = int(pick(rng, (60, 90, 120))), int(pick(rng, (20, 30, 40)))
    j = pick(rng, (0.05, 0.1, 0.3, 0.5))
    ratio = z_in / z_out
    referred = j * ratio**2
    return Question(
        f"A compressor wheel of {sig(j, 6)} kg·m² turns on a pinion of {z_out} teeth, driven by a bull gear of {z_in} "
        "on the motor's shaft. What inertia does it add, referred to the motor's shaft?",
        referred,
        f"The pinion turns {z_in}/{z_out} = {number(ratio)} times as fast, so its kinetic energy is that of "
        f"J n² on the motor's shaft: {sig(j, 6)} × {number(ratio)}² = {number(referred)} kg·m². A small wheel at high "
        "speed weighs a lot on the motor.",
        unit="kg·m²",
        setup=dict(preset=COMPRESSOR_NAME, rpm=1490.0, tab=TAB_MODES, element=6),
    )


def _critical(rng: np.random.Generator) -> Question:
    f, order = pick(rng, (12, 20, 35, 52.3, 97.3)), pick(rng, (1, 2, 3, 6))
    rpm = 60 * f / order
    return Question(
        f"A drive train's mode is at {sig(f, 6)} Hz. At what speed does a {sig(order, 6)}× excitation meet it?",
        rpm,
        f"The order's frequency is {sig(order, 6)} × rpm/60; it equals {sig(f, 6)} Hz at 60 × {sig(f, 6)}/"
        f"{sig(order, 6)} = {number(rpm)} rpm.",
        unit="rpm",
    )


def _margin(rng: np.random.Generator) -> Question:
    # no pair puts the 2× critical (30 f rpm) on the running speed: a 0 % margin no tolerance could mark
    f, rpm = pick(rng, (45, 50, 52.3, 55, 60)), pick(rng, (1200, 1450, 1480, 1780))
    order = 2.0
    critical = 60 * f / order
    margin = 100 * separation(critical, rpm)
    return Question(
        f"A misaligned coupling excites 2× the running speed of {sig(rpm, 6)} rpm; the train's mode is at "
        f"{sig(f, 6)} Hz. How far is that critical from the running speed, as a percentage of it?",
        margin,
        f"The 2× line meets {sig(f, 6)} Hz at 60 × {sig(f, 6)}/2 = {number(critical)} rpm, {number(margin)} % "
        f"{'above' if critical > rpm else 'below'} {sig(rpm, 6)} rpm. API 617 asks for 10 %.",
        unit="%",
        tolerance=0.02,
    )


def _tooth_pass(rng: np.random.Generator) -> Question:
    teeth, f = int(pick(rng, (40, 60, 90, 120))), pick(rng, (1500, 2000, 2688, 3000))
    rpm = 60 * f / teeth
    return Question(
        f"A gear of {teeth} teeth turns at the motor's speed, and the mesh's own mode is at {sig(f, 6)} Hz. At what "
        "motor speed does the tooth-pass meet it?",
        rpm,
        f"The teeth pass at z × rpm/60 = {teeth} × rpm/60 Hz, which is {sig(f, 6)} Hz at 60 × {sig(f, 6)}/{teeth} = "
        f"{number(rpm)} rpm.",
        unit="rpm",
        setup=dict(preset=COMPRESSOR_NAME, rpm=1490.0, element=3),
    )


def _node(rng: np.random.Generator) -> Question:
    j1, j2 = pick(rng, (1, 2, 4)), pick(rng, (5, 10, 20))
    share = 100 * j2 / (j1 + j2)
    return Question(
        f"A {sig(j1, 6)} kg·m² motor and a {sig(j2, 6)} kg·m² fan on one shaft twist in their mode. How far along the "
        "shaft from the motor is the node, the point that doesn't swing, as a percentage of its length?",
        share,
        f"The two swing opposite, J₁θ₁ = −J₂θ₂ (no net momentum), so θ₁/θ₂ = −{sig(j2, 6)}/{sig(j1, 6)}, and the "
        f"twist falls linearly along the shaft: the node is J₂/(J₁ + J₂) = {number(share)} % of the way, near the "
        "heavier disk.",
        unit="%",
        tolerance=0.01,
        setup=dict(train=_fan(j1, j2, FAN.links[0].stiffness), tab=TAB_MODES),
    )


def _softer_coupling(rng: np.random.Generator) -> Question:
    return Question(
        "The motor and fan's coupling is made four times softer. What happens to the train's frequency?",
        0,
        "It halves, 52.3 Hz to 26.2 Hz: f ∝ √k. The 2× critical moves from 1569 to 785 rpm, below the running "
        "speed, passed on the way up.",
        choices=("It halves", "It falls to a quarter", "It falls by about a quarter", "It stays the same"),
        why=(
            "",
            "f ∝ √k: a quarter of the stiffness is half the frequency, not a quarter of it.",
            "f ∝ √k, so four times softer halves it: 52.3 to 26.2 Hz.",
            "The coupling is the train's spring: softer, and its frequency falls, as √k.",
        ),
        setup=dict(train=_fan(2.0, 10.0, FAN.links[0].stiffness / 4)),
        predict=True,
    )


def _rigid_gears(rng: np.random.Generator) -> Question:
    return Question(
        "The geared compressor's mesh is treated as rigid, the two gears merged into one inertia. What happens to "
        "its two lower modes, 38.9 and 83.1 Hz?",
        0,
        "They barely move (0.05 % and 0.01 %): the mesh is far stiffer than the couplings, so they hardly twist it. "
        "Only the 2688 Hz mode, the gears bouncing on their teeth, is lost.",
        choices=("They barely move", "They rise a lot", "They fall a lot", "They disappear"),
        why=(
            "",
            "The mesh was already far stiffer than the couplings, so the lower modes hardly twist it: making it "
            "rigid barely moves them.",
            "Merging the gears keeps their inertia, and the lower modes hardly twist the mesh: they barely move.",
            "Only the mode of the gears bouncing on their teeth, at 2688 Hz, is lost; the lower two hardly twist "
            "the mesh.",
        ),
        setup=dict(preset=COMPRESSOR_NAME, rpm=1490.0, tab=TAB_MODES),
        predict=True,
    )


def _faster_running(rng: np.random.Generator) -> Question:
    return Question(
        "The motor and fan are run 10 % faster. What happens to the torsional critical speeds?",
        0,
        "Nothing: the train's frequencies don't depend on its speed, so the criticals stay where they are. Only the "
        "band around the running speed moves, here onto the 2× critical at 1569 rpm.",
        choices=(
            "They stay where they are",
            "They rise 10 %",
            "They fall 10 %",
            "They rise as the speed squared",
        ),
        why=(
            "",
            "The train's frequencies come from its inertias and stiffnesses, not its speed: the criticals stay, and "
            "the running speed moves toward them.",
            "The train's frequencies come from its inertias and stiffnesses, not its speed: the criticals stay, and "
            "the running speed moves toward them.",
            "A forcing's size can grow with the speed; the frequencies, from J and k, don't move.",
        ),
        setup=dict(rpm=1630.0, theory=True),
        predict=True,
    )


def _coupling_spec(rng: np.random.Generator) -> Question:
    j1, j2 = pick(rng, (1, 2, 4)), pick(rng, (5, 10, 20))
    rpm = pick(rng, (1000, 1480, 1780, 2960))
    stiff = j1 * j2 / (j1 + j2)  # k = (2πf)² J₁J₂/(J₁ + J₂)

    def k_at(ratio: float) -> float:
        """The coupling (N·m/rad) whose 2× critical is at `ratio` × the running speed."""
        return (TWO_PI * 2 * ratio * rpm / 60) ** 2 * stiff

    softest, stiffest = rounded(k_at(0.95) / 1000), rounded(k_at(1.35) / 1000)  # kN·m/rad
    design = rounded(k_at(1.2) / 1000)
    start = rounded(k_at(1.0) / 1000)

    def goal(t: TorsionalTrial):
        train = t.drive_train()
        running = t.running_rpm()
        band = [c for c in criticals(train, 1e9) if separation(c.rpm, running) < MARGIN / 100]
        two = train.n == 2 and isinstance(train.links[0], Shaft)
        k = train.links[0].stiffness / 1000 if two else math.nan
        near = min((separation(c.rpm, running) for c in criticals(train, 1e9)), default=math.inf)
        return (
            Requirement("Two disks on a coupling", f"{train.n} disks", two),
            kept("The motor's inertia", train.discs[0].inertia, j1, "kg·m²"),
            kept("The fan's inertia", train.discs[-1].inertia, j2, "kg·m²"),
            kept("The running speed", running, rpm, "rpm"),
            Requirement(
                f"No critical within {sig(MARGIN, 6)} % of the running speed",
                f"the nearest {number(100 * near)} % away",
                two and not band,
            ),
            at_least("The coupling (it must carry the torque)", k, softest, "kN·m/rad"),
            at_most("The coupling (stiffer ones cost more)", k, stiffest, "kN·m/rad"),
        )

    return Question(
        f"A {sig(j1, 6)} kg·m² motor drives a {sig(j2, 6)} kg·m² fan at {sig(rpm, 6)} rpm, and the coupling's "
        f"misalignment excites 2×. Choose the coupling's stiffness, between {number(softest)} and {number(stiffest)} "
        f"kN·m/rad, so no torsional critical is within {sig(MARGIN, 6)} % of the running speed.",
        0,
        f"The 2× line meets f = √(k (J₁ + J₂)/J₁J₂)/2π at 30 f rpm, so the critical goes as √k. Within "
        f"{sig(MARGIN, 6)} % is from {number(k_at(0.9) / 1000)} to {number(k_at(1.1) / 1000)} kN·m/rad; the softest "
        f"coupling allowed is above the lower end, so it has to be stiffer: {number(k_at(1.1) / 1000)} kN·m/rad or "
        f"more ({sig(design, 6)} puts the critical 20 % above). The 1× critical is twice as fast, far above.",
        setup=dict(train=_fan(j1, j2, 1000 * start), rpm=rpm, element=1, theory=True),
        goal=goal,
        design=dict(train=_fan(j1, j2, 1000 * design), rpm=rpm, element=1, theory=True),
    )


PROBLEMS = tuple(
    Problem(key, title, "torsional_page", f"See {page_link('torsional_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("two-discs", "Two disks on a shaft", "torsion", "Torsional vibration", _two_discs),
        ("shaft-stiffness", "A shaft's stiffness", "torsion", "Torsional vibration", _shaft_stiffness),
        ("referred", "An inertia through a gear", "gears", "Gears", _referred),
        ("critical", "A critical speed", "interference", "The interference diagram", _critical),
        ("margin", "The margin to a critical", "interference", "The interference diagram", _margin),
        ("tooth-pass", "Tooth-pass meets the mesh", "gears", "Gears", _tooth_pass),
        ("node", "Where the node is", "torsion", "Torsional vibration", _node),
        ("softer-coupling", "Predict: a softer coupling", "torsion", "Torsional vibration", _softer_coupling),
        ("rigid-gears", "Predict: rigid gears", "gears", "Gears", _rigid_gears),
        ("faster-running", "Predict: running faster", "interference", "The interference diagram", _faster_running),
        ("coupling-spec", "Spec: a coupling's stiffness", "interference", "The interference diagram", _coupling_spec),
    )
)

NOTES_HTML = load_notes("torsional", figures=torsional_figures.FIGURES, trials=trials_html(TRIALS))
