"""Quarter-car page: a suspension on a rough road, and the conflict between comfort, grip and travel.

Left: the road (ISO 8608 class and speed) and the car (body and wheel masses, spring, damper, tire). Center: the
body's acceleration and the tire's dynamic load as PSDs, with their RMS values. Right: the comfort–grip trade-off
over springs and dampers, each output against the damper, a drive over a synthesized road, and the Theory. The
page has its own model (core/quarter_car.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from ..core.practice import Prediction, Problem, Question, Requirement, at_most, kept, number, pick
from ..core.quarter_car import (
    CLASS_NAMES,
    CLASSES,
    TWO_PI,
    Car,
    Output,
    Road,
    drive,
    response,
    tradeoff,
)
from ..course import quarter_figures
from ..course.links import load_notes, page_link
from ..course.style import colors
from ..course.trials_text import trials_html
from ..view_models.text import number as sig
from . import coalesce, settle_plots
from .challenge import ChallengeBox
from .drag import DragDot, DragLine
from .lesson import (
    Form,
    TrialBox,
    column,
    combo,
    connect_all,
    fmt,
    mark,
    marker,
    note_label,
    plot,
    readout_label,
    set_quietly,
    stack,
    theory,
    three_panes,
)
from .playback import Playback
from .quarter_car_view import QuarterCarView
from .theming import add_legend

TAB_TRADEOFF, TAB_DAMPER, TAB_DRIVE = range(3)
DAMPERS = np.geomspace(150.0, 10e3, 48)  # N·s/m
SPRING_FACTORS = (0.5, 1.0, 2.0, 4.0)  # the trade-off's springs, × the car's
DRIVE_S = 60.0  # s of road driven; the plot shows the first WINDOW_S
WINDOW_S = 8.0


@dataclass(frozen=True)
class CarTrial:
    name: str
    note: str
    grade: str = "C"
    speed_kmh: float = 72.0
    sprung: float = 300.0
    unsprung: float = 40.0
    spring: float = 20.0  # kN/m
    damper: float = 1500.0  # N·s/m
    tyre: float = 200.0  # kN/m
    tab: int = TAB_TRADEOFF
    predict: Prediction | None = None  # asked before it runs (Things to try)


TRIALS = (
    CarTrial(
        "A car on an average road",
        "A quarter of a family car (300 kg of body on 20 kN/m and 1.5 kN·s/m, a 40 kg wheel on a 200 kN/m tire) "
        "at 72 km/h on a class C road. The body bounces at 1.24 Hz and the wheel hops at 11.8 Hz. The body's "
        "acceleration is 1.48 m/s² RMS, the suspension travels 10.7 mm RMS, and the tire's load swings by 24 % "
        "of its static load.",
    ),
    CarTrial(
        "Rougher and faster",
        "Each ISO class is four times the last's PSD, so twice its RMS, and the road's velocity is white with a "
        "PSD in proportion to <m>v</m>, so the RMS grows as <m>√v</m>. Class D at 108 km/h: 3.63 m/s², and the tire's load swings by 59 % of "
        "its static load RMS: it leaves the road 4.4 % of the time.",
        grade="D",
        speed_kmh=108.0,
    ),
    CarTrial(
        "A softer damper",
        "The damper at 830 N·s/m, the best for comfort on this spring (<m>ζ</m> = 0.17 on the body): 1.36 m/s², 8 % "
        "better. But the wheel hop is now lightly damped: the tire's load swings by 29 %, and the suspension "
        "travels 14.4 mm.",
        damper=830.0,
        tab=TAB_DAMPER,
        predict=Prediction(
            "The damper softened from 1.5 to 0.83 kN·s/m. What happens to comfort, and to the tire's grip?",
            (
                "Comfort worsens, grip improves",
                "Both worsen",
                "Both improve",
                "Comfort improves, grip worsens",
            ),
            3,
            why=(
                "That's a harder damper. Softening it takes the harshness out but lets the wheel hop, worsening grip.",
                "A softer damper passes less of the road's harshness to the body: comfort improves; it's grip that suffers.",
                "The damper is the conflict: softer lets the body ride more gently, but it also lets the wheel hop more freely, so the tire's load swings more.",
                '',
            ),
        ),
    ),
    CarTrial(
        "A firmer damper",
        "The damper at 2.3 kN·s/m, the best for the tire's grip (<m>ζ</m> = 0.48): its load swings by 23 %, while the "
        "body's acceleration rises to 1.72 m/s². No damper is best for both: the classic conflict.",
        damper=2340.0,
        tab=TAB_DAMPER,
        predict=Prediction(
            "The damper firmed up from 1.5 to 2.3 kN·s/m. What happens to comfort, and to the tire's grip?",
            (
                "Comfort worsens, grip improves",
                "Both worsen",
                "Both improve",
                "Comfort improves, grip worsens",
            ),
            0,
            why=(
                '',
                "A firmer damper holds the wheel to the road: the tire's load swings less, by 23 %. It's comfort that pays.",
                'A firmer damper passes more of the road to the body: its acceleration rises to 1.72 m/s². Only grip improves.',
                "That's softening it. Firmed up, it passes more of the road to the body and holds the wheel down better.",
            ),
        ),
    ),
    CarTrial(
        "A softer spring",
        "The spring halved to 10 kN/m: the body bounces at 0.90 Hz and its acceleration falls to 1.35 m/s², "
        "9 % lower at the same damper (the Trade-off tab's curves move left as the spring softens). The price is "
        "sag: the body sits 294 mm down on its spring, twice as far, so a soft car needs room to move and "
        "springs that level themselves, as luxury cars' air springs do.",
        spring=10.0,
    ),
    CarTrial(
        "A heavier wheel",
        "The unsprung mass up from 40 to 60 kg (heavier wheels, a solid axle): the wheel hops at 9.6 Hz, and "
        "the tire's load swings by 26 % instead of 24 %. Unsprung mass costs grip, which is why racing cars "
        "chase light wheels and inboard brakes.",
        unsprung=60.0,
        predict=Prediction(
            "The wheel up from 40 to 60 kg (heavier wheels, a solid axle). What happens to the tire's grip?",
            (
                "It stays the same",
                "It improves",
                "It worsens",
            ),
            2,
            why=(
                "Unsprung mass moves the wheel hop (9.6 Hz, not 11.8), and with it the swing in the tire's load.",
                "A heavier wheel is harder for the tire to keep on the road: it hops lower and harder, and the tire's load swings more.",
                '',
            ),
        ),
    ),
    CarTrial(
        "A drive to check the spectra",
        "A minute of class C road at 72 km/h, synthesized from the PSD, and the car stepped over it exactly "
        "(Drive tab). The record's RMS values come within a percent or two of the PSDs' areas: the frequency "
        "domain's answer is what the car feels.",
        tab=TAB_DRIVE,
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _road_psd(rng: np.random.Generator) -> Question:
    grade = CLASS_NAMES[int(pick(rng, (1, 2, 3, 4)))]
    kmh, f = pick(rng, (36, 72, 108)), pick(rng, (1, 2, 5, 10))
    gd0 = CLASSES[grade]
    v = kmh / 3.6
    G = float(Road(grade, v).psd(np.array([f]))[0])
    return Question(
        f"A class {grade} road (G<sub>d</sub>(n₀) = {sig(gd0 * 1e6, 6)}×10⁻⁶ m³, n₀ = 0.1 cycles/m) driven at {sig(kmh, 6)} km/h. "
        f"What is its height's PSD in time at {sig(f, 6)} Hz?",
        1e6 * G,
        f"G<sub>d</sub>(n) = G<sub>d</sub>(n₀)(n/n₀)<sup>−2</sup>, and at v = {number(v)} m/s a frequency f is n = f/v, "
        f"so G<sub>z</sub>(f) = G<sub>d</sub>(f/v)/v = G<sub>d</sub>(n₀) n₀² v/f² = {sig(gd0 * 1e6, 6)}×10⁻⁶ × 0.01 × "
        f"{number(v)}/{sig(f, 6)}² = {number(1e6 * G)} mm²/Hz.",
        unit="mm²/Hz",
        setup=dict(grade=grade, speed_kmh=kmh),
    )


def _rougher_faster(rng: np.random.Generator) -> Question:
    steps, times = int(pick(rng, (1, 2))), pick(rng, (2, 4, 9))
    factor = 2**steps * math.sqrt(times)
    grade = CLASS_NAMES[2 + steps]
    return Question(
        f"A car on a class C road goes onto a class {grade} road ({steps} class{'es' if steps > 1 else ''} rougher) "
        f"at {sig(times, 6)} times the speed. By what factor does its RMS body acceleration grow?",
        factor,
        f"Each class has four times the last's PSD, twice its RMS: × {sig(2**steps, 6)}. The road's PSD in time grows as v "
        f"(its velocity is white, of intensity ∝ v), so the RMS as √v: × √{sig(times, 6)} = {number(math.sqrt(times))}. "
        f"Together × {number(factor)}, the car's transfer unchanged.",
        unit="times",
        tolerance=0.01,
        setup=dict(grade=grade, speed_kmh=36.0 * times),
    )


def _bounce(rng: np.random.Generator) -> Question:
    ms, ks, kt = pick(rng, (250, 300, 400, 500)), pick(rng, (15, 20, 30, 40)), pick(rng, (150, 200, 250))
    keff = ks * kt / (ks + kt) * 1e3
    f = math.sqrt(keff / ms) / TWO_PI
    return Question(
        f"A quarter-car's body is {sig(ms, 6)} kg on a {sig(ks, 6)} kN/m spring, over a {sig(kt, 6)} kN/m tire. Roughly where does it "
        "bounce?",
        f,
        f"The wheel is light, so the body sits on the spring and the tire in series: k = k<sub>s</sub>k<sub>t</sub>/"
        f"(k<sub>s</sub> + k<sub>t</sub>) = {number(keff / 1e3)} kN/m, and f = √(k/m<sub>s</sub>)/2π = {number(f)} Hz.",
        unit="Hz",
        setup=dict(sprung=ms, spring=ks, tyre=kt),
    )


def _wheel_hop(rng: np.random.Generator) -> Question:
    mu, ks, kt = pick(rng, (30, 40, 50, 60)), pick(rng, (15, 20, 30)), pick(rng, (150, 200, 250))
    f = math.sqrt((ks + kt) * 1e3 / mu) / TWO_PI
    return Question(
        f"A {sig(mu, 6)} kg wheel between a {sig(ks, 6)} kN/m suspension spring and a {sig(kt, 6)} kN/m tire, under a heavy body. "
        "Roughly where does it hop?",
        f,
        f"The body barely moves at that frequency, so the wheel bounces on both springs at once: "
        f"f = √((k<sub>s</sub> + k<sub>t</sub>)/m<sub>u</sub>)/2π = √({number((ks + kt) * 1e3)}/{sig(mu, 6)})/2π = "
        f"{number(f)} Hz.",
        unit="Hz",
        setup=dict(unsprung=mu, spring=ks, tyre=kt),
    )


def _body_zeta(rng: np.random.Generator) -> Question:
    ms, ks, c = pick(rng, (250, 300, 400)), pick(rng, (15, 20, 30)), pick(rng, (800, 1200, 1500, 2500))
    zeta = Car(sprung=ms, spring=ks * 1e3, damper=c).body_zeta()
    return Question(
        f"A {sig(ms, 6)} kg body on a {sig(ks, 6)} kN/m spring and a {sig(c, 6)} N·s/m damper. What is its damping ratio on the "
        "suspension (the wheel held)?",
        zeta,
        f"ζ = c/(2√(k<sub>s</sub>m<sub>s</sub>)) = {sig(c, 6)}/(2√({number(ks * 1e3)} × {sig(ms, 6)})) = {number(zeta)}.",
        tolerance=0.01,
        setup=dict(sprung=ms, spring=ks, damper=c),
    )


def _sag(rng: np.random.Generator) -> Question:
    ms, ks = pick(rng, (250, 300, 400, 500)), pick(rng, (10, 15, 20, 30))
    sag = ms * 9.81 / (ks * 1e3)
    return Question(
        f"A {sig(ms, 6)} kg body sits on a {sig(ks, 6)} kN/m suspension spring. How far does it sag under its weight?",
        1000 * sag,
        f"δ = m<sub>s</sub>g/k<sub>s</sub> = {sig(ms, 6)} × 9.81/{number(ks * 1e3)} = {number(1000 * sag)} mm. A softer "
        "spring is more comfortable but sags further.",
        unit="mm",
        tolerance=0.01,
    )


def _lift(rng: np.random.Generator) -> Question:
    ratio = pick(rng, (0.3, 0.4, 0.5, 0.6))
    share = 100 * 0.5 * math.erfc(1 / (math.sqrt(2) * ratio))
    return Question(
        f"A tire's dynamic load is Gaussian, its RMS {sig(100 * ratio, 6)} % of the static load. What percentage of the time "
        "is the tire off the road?",
        share,
        f"It leaves the road when the dynamic load falls below −W: W/σ = {number(1 / ratio)} standard deviations "
        f"down, a fraction Φ(−{number(1 / ratio)}) = ½ erfc({number(1 / ratio)}/√2) = {number(share)} % of the time.",
        unit="%",
        tolerance=0.02,
    )


def _soft_damper(rng: np.random.Generator) -> Question:
    return Question(
        "The family car's damper is softened from 1.5 to 0.83 kN·s/m. What happens to comfort and grip?",
        0,
        "Comfort improves (the body's acceleration falls 8 %, 1.48 to 1.36 m/s²) and grip worsens (the tire's load "
        "swings by 29 % of its static load, not 24 %): the wheel hop is now lightly damped.",
        choices=(
            "Comfort improves, grip worsens",
            "Both improve",
            "Both worsen",
            "Comfort worsens, grip improves",
        ),
        why=(
            "",
            "The damper is the conflict: softer lets the body ride more gently, but it also lets the wheel hop more "
            "freely, so the tire's load swings more.",
            "A softer damper passes less of the road's harshness to the body: comfort improves; it's grip that "
            "suffers.",
            "That's a harder damper. Softening it takes the harshness out but lets the wheel hop, worsening grip.",
        ),
        setup=dict(damper=830.0, tab=TAB_DAMPER),
        predict=True,
    )


def _heavy_wheel(rng: np.random.Generator) -> Question:
    return Question(
        "The car's wheel gets heavier, 40 to 60 kg (a solid axle). What happens to its grip?",
        0,
        "It worsens: the wheel hops lower and harder (9.6 Hz, not 11.8), and the tire's load swings by 26 % of its "
        "static load, not 24 %. Unsprung mass costs grip.",
        choices=("It worsens", "It improves", "It stays the same"),
        why=(
            "",
            "A heavier wheel is harder for the tire to keep on the road: it hops lower and harder, and the tire's "
            "load swings more.",
            "Unsprung mass moves the wheel hop (9.6 Hz, not 11.8), and with it the swing in the tire's load.",
        ),
        setup=dict(unsprung=60.0),
        predict=True,
    )


def _faster(rng: np.random.Generator) -> Question:
    return Question(
        "The car drives the same road four times as fast, 36 to 144 km/h. What happens to its RMS body acceleration?",
        0,
        "It doubles (1.05 to 2.09 m/s²): the road's PSD in time grows as v, so every RMS grows as √v.",
        choices=("It doubles", "It grows four times", "It grows sixteen times", "It stays the same"),
        why=(
            "",
            "The road's PSD in time grows as v, and the mean square with it: the RMS grows as √v, so twice.",
            "Even the mean square grows only four times (the PSD in time goes as v); the RMS, its square root, "
            "doubles.",
            "Faster over the same road the bumps come quicker, and the PSD in time grows as v: the RMS grows as √v.",
        ),
        setup=dict(speed_kmh=144.0),
        predict=True,
    )


def _damper_spec(rng: np.random.Generator) -> Question:
    grade = CLASS_NAMES[int(pick(rng, (1, 2, 3)))]
    kmh = pick(rng, (54, 72, 90))
    cd = pick(rng, (1000, 1200, 1500, 1800, 2000))
    base = Car()
    r = response(Car(damper=cd), Road(grade, kmh / 3.6))
    most_body = float(f"{1.02 * r.rms[Output.BODY]:.3g}")
    most_tyre = float(f"{102 * r.load_ratio:.3g}")

    def goal(t: CarTrial):
        car = Car(t.sprung, t.unsprung, 1e3 * t.spring, t.damper, 1e3 * t.tyre)
        now = response(car, Road(t.grade, t.speed_kmh / 3.6))
        return (
            Requirement(f"A class {grade} road", f"class {t.grade}", t.grade == grade),
            kept("The speed", t.speed_kmh, kmh, "km/h"),
            kept("The body", t.sprung, base.sprung, "kg"),
            kept("The wheel", t.unsprung, base.unsprung, "kg"),
            kept("The spring", t.spring, base.spring / 1e3, "kN/m"),
            kept("The tire", t.tyre, base.tyre / 1e3, "kN/m"),
            at_most("The body's RMS acceleration", now.rms[Output.BODY], most_body, "m/s²"),
            at_most("The tire load's RMS", 100 * now.load_ratio, most_tyre, "% of static"),
        )

    return Question(
        f"The family car (300 kg body, 40 kg wheel, 20 kN/m spring, 200 kN/m tire) at {sig(kmh, 6)} km/h on a class {grade} "
        f"road. Choose its damper so that the body's RMS acceleration is at most {number(most_body)} m/s² and the "
        f"tire's load swings by at most {number(most_tyre)} % of its static load, RMS.",
        0,
        f"A softer damper helps comfort and a firmer one grip, so the two limits leave a window between them. "
        f"{sig(cd, 6)} N·s/m gives {number(r.rms[Output.BODY])} m/s² and {number(100 * r.load_ratio)} %; the Damper tab "
        "shows how each moves either side of it.",
        setup=dict(grade=grade, speed_kmh=kmh, damper=300.0, tab=TAB_DAMPER),
        goal=goal,
        design=dict(grade=grade, speed_kmh=kmh, damper=cd, tab=TAB_DAMPER),
    )


PROBLEMS = tuple(
    Problem(
        key,
        title,
        "quarter_car_page",
        f"See {page_link('quarter_car_page', anchor, section)}.",
        make,
        figure="" if anchor == "road" else "fig:quarter",  # the car, for what its masses and springs do
    )
    for key, title, anchor, section, make in (
        ("road-psd", "A road's PSD in time", "road", "A road as a random input", _road_psd),
        ("rougher-faster", "Rougher and faster", "road", "A road as a random input", _rougher_faster),
        ("bounce", "Body bounce", "quarter-car", "The quarter-car", _bounce),
        ("wheel-hop", "Wheel hop", "quarter-car", "The quarter-car", _wheel_hop),
        ("body-zeta", "The body's damping", "conflict", "The conflict", _body_zeta),
        ("sag", "Sag", "conflict", "The conflict", _sag),
        ("lift", "The tire off the road", "quarter-car", "The quarter-car", _lift),
        ("soft-damper", "Predict: a softer damper", "conflict", "The conflict", _soft_damper),
        ("heavy-wheel", "Predict: a heavier wheel", "conflict", "The conflict", _heavy_wheel),
        ("faster", "Predict: four times as fast", "road", "A road as a random input", _faster),
        ("damper-spec", "Spec: a damper for comfort and grip", "conflict", "The conflict", _damper_spec),
    )
)

TIPS = {
    "grade": "<p>ISO 8608's road class: A (very good) to H (very poor), each with four times the last's "
    "displacement PSD.</p>",
    "speed": "<p>The car's speed: the road's spatial PSD becomes a PSD in time.</p>",
    "sprung": "<p>The body's share on this wheel.</p>",
    "unsprung": "<p>The wheel, tire, brake and part of the axle and suspension.</p>",
    "spring": "<p>The suspension spring (at the wheel).</p>",
    "damper": "<p>The suspension damper (at the wheel).</p>",
    "tyre": "<p>The tire's vertical stiffness.</p>",
}
PSD_TIP = (
    "<p>The output's PSD over the road's: |H(f)|² G<sub>z</sub>(f). Dotted: the body-bounce and wheel-hop "
    "frequencies.</p>"
)
TRADE_TIP = (
    "<p>The RMS body acceleration (comfort) against the tire load's RMS over its static load (grip): "
    "a curve per spring, the damper rising along it. Lower left is better. Drag the dot along its curve to change "
    "the damper.</p>"
)
DAMPER_TIP = (
    "<p>Each output's RMS against the damper, over its value at the car's damper. Drag the car's damper line (◀▶) "
    "to change it.</p>"
)
TRADE_DOT_TIP = (
    "<p>This car. Drag it along its spring's curve to try a softer or a firmer damper: the Damper box and the PSDs "
    "follow.</p>"
)
DAMPER_LINE_TIP = "<p>The car's damper. Drag it to try another: the Damper box and the PSDs follow.</p>"
DRIVE_TIP = "<p>The road's height (top) and the body's acceleration (bottom) on the synthesized road.</p>"

NOTES_HTML = load_notes("quarter_car", figures=quarter_figures.FIGURES, trials=trials_html(TRIALS))


class QuarterCarPage(QtWidgets.QWidget):
    """Controls on the left, the PSDs in the center, the trade-off, damper sweep and drive on the right."""

    follows_chain = False  # MainWindow: this page has its own model, not the chain

    def __init__(self, parent: QtWidgets.QWidget | None = None) -> None:
        super().__init__(parent)
        self.trials = TrialBox(
            [t.name for t in TRIALS],
            "<p>Each sets up the road and the car to show one idea from the Theory tab.</p>",
            predictions=[t.predict for t in TRIALS],
        )
        self.trials.picked.connect(self.load_trial)
        self.challenge = ChallengeBox(self, PROBLEMS)

        road = Form("Road")
        self.grade = combo([f"{c}: G_d(n₀) = {sig(CLASSES[c] * 1e6, 6)}×10⁻⁶ m³" for c in CLASS_NAMES], TIPS["grade"])
        self.grade.setCurrentIndex(CLASS_NAMES.index("C"))
        road.add("ISO 8608 class:", self.grade, TIPS["grade"])
        self.speed = road.number("Speed:", 5.0, 250.0, 72.0, 0, " km/h", TIPS["speed"])

        car = Form("Car (one corner)")
        self.sprung = car.number("Body mₛ:", 50.0, 2000.0, 300.0, 0, " kg", TIPS["sprung"])
        self.unsprung = car.number("Wheel mᵤ:", 5.0, 300.0, 40.0, 0, " kg", TIPS["unsprung"])
        self.spring = car.number("Spring kₛ:", 2.0, 500.0, 20.0, 1, " kN/m", TIPS["spring"])
        self.damper = car.number("Damper cₛ:", 0.0, 20000.0, 1500.0, 0, " N·s/m", TIPS["damper"])
        self.tyre = car.number("Tire kₜ:", 20.0, 2000.0, 200.0, 0, " kN/m", TIPS["tyre"])
        self.car_info = note_label()
        car.row(self.car_info)

        connect_all(
            (self.grade, self.speed, self.sprung, self.unsprung, self.spring, self.damper, self.tyre), self.redraw
        )

        # --- center
        self.body_plot = plot(
            "Body acceleration PSD", "(m/s²)²/Hz", "Frequency", "Hz", log_x=True, log_y=True, height=150
        )
        self.tyre_plot = plot("Tire load PSD", "N²/Hz", "Frequency", "Hz", log_x=True, log_y=True, height=150)
        self.tyre_plot.setXLink(self.body_plot)
        self.body_item, self.tyre_item = pg.PlotDataItem(), pg.PlotDataItem()
        self.mode_lines = [[pg.InfiniteLine(angle=90), pg.InfiniteLine(angle=90)] for _ in range(2)]
        for p, item, lines in (
            (self.body_plot, self.body_item, self.mode_lines[0]),
            (self.tyre_plot, self.tyre_item, self.mode_lines[1]),
        ):
            p.setToolTip(PSD_TIP)
            for line in lines:
                p.addItem(line)
            p.addItem(item)
        self.readout = readout_label()

        # --- right
        self.trade_plot = plot("Tire load RMS / static load", None, "Body acceleration RMS", "m/s²", height=200)
        self.trade_plot.setToolTip(TRADE_TIP)
        add_legend(self.trade_plot.getPlotItem(), offset=(-10, 10))
        self.trade_items = [pg.PlotDataItem(name=f"spring × {sig(s, 6)}") for s in SPRING_FACTORS]
        self.trade_now = DragDot(TRADE_DOT_TIP)
        self.trade_now.dragged.connect(self._on_damper_dragged)
        self.trade_best = (marker(10, "t"), marker(10, "s"))
        for item in (*self.trade_items, *self.trade_best, self.trade_now):
            self.trade_plot.addItem(item)
        self.trade_note = note_label()

        self.damper_plot = plot("RMS / at the car's damper", None, "Damper", "N·s/m", log_x=True, height=200)
        self.damper_plot.setToolTip(DAMPER_TIP)
        add_legend(self.damper_plot.getPlotItem(), offset=(-10, 10))
        self.damper_items = {o: pg.PlotDataItem(name=o.value) for o in Output}
        self.damper_now = DragLine(DAMPER_LINE_TIP, log=True, bounds=(float(DAMPERS[0]), float(DAMPERS[-1])))
        self.damper_now.dragged.connect(self._on_damper_dragged)
        self.damper_mins = {o: marker(10) for o in (Output.BODY, Output.TYRE)}
        for item in (self.damper_now, *self.damper_items.values(), *self.damper_mins.values()):
            self.damper_plot.addItem(item)
        self.damper_note = note_label()

        self.car_view = QuarterCarView()
        self.car_view.setMinimumHeight(150)
        self.playback = Playback(self, "Quarter-car drive", speed=0.5)
        self.playback.moved.connect(self.car_view.set_time)
        self.road_plot = plot("Road height", "m", "Time", "s", height=110)
        self.acc_plot = plot("Body acceleration", "m/s²", "Time", "s", height=150)
        self.acc_plot.setXLink(self.road_plot)
        self.road_item, self.acc_item = pg.PlotDataItem(), pg.PlotDataItem()
        self.road_plot.addItem(self.road_item)
        self.acc_plot.addItem(self.acc_item)
        for p in (self.road_plot, self.acc_plot):
            p.setToolTip(DRIVE_TIP)
            self.playback.add_cursor(p)
        self.drive_note = note_label()

        self.notes = theory(NOTES_HTML)
        self.tabs = QtWidgets.QTabWidget()
        self.tabs.addTab(column(self.trade_plot, self.trade_note, stretch=False), "Trade-off")
        self.tabs.addTab(column(self.damper_plot, self.damper_note, stretch=False), "Damper")
        self.tabs.addTab(
            column(self.car_view, self.playback.bar(), self.road_plot, self.acc_plot, self.drive_note, stretch=False),
            "Drive",
        )
        self.tabs.addTab(self.notes, "Theory")
        self.tabs.currentChanged.connect(self._draw_tab)

        three_panes(
            self,
            column(self.trials, self.challenge, road, car),
            stack((self.body_plot, 1), (self.tyre_plot, 1), (self.readout, 0)),
            self.tabs,
        )
        self.apply_theme()

    # ------------------------------------------------------------- inputs
    def load_trial(self, index: int) -> None:
        self.apply_trial(TRIALS[index])

    def load_setup(self, setup: dict) -> None:
        """Set the page up as a practice problem's `setup` says (a trial's fields, with no note)."""
        self.apply_trial(CarTrial("", "", **setup))

    def practice_state(self) -> CarTrial:
        """The page's settings, as a trial: what a practice spec checks."""
        return CarTrial(
            "",
            "",
            CLASS_NAMES[self.grade.currentIndex()],
            self.speed.value(),
            self.sprung.value(),
            self.unsprung.value(),
            self.spring.value(),
            self.damper.value(),
            self.tyre.value(),
            self.tabs.currentIndex(),
        )

    def apply_trial(self, t: CarTrial) -> None:
        for box, value in (
            (self.grade, CLASS_NAMES.index(t.grade)),
            (self.speed, t.speed_kmh),
            (self.sprung, t.sprung),
            (self.unsprung, t.unsprung),
            (self.spring, t.spring),
            (self.damper, t.damper),
            (self.tyre, t.tyre),
        ):
            set_quietly(box, value)
        if t.note:
            self.trials.show_note(t.note)
        self.tabs.setCurrentIndex(t.tab)
        self.redraw()
        if t.tab == TAB_DRIVE:
            self.playback.play()  # the car driven from the start

    @property
    def car(self) -> Car:
        return Car(
            self.sprung.value(),
            self.unsprung.value(),
            1e3 * self.spring.value(),
            self.damper.value(),
            1e3 * self.tyre.value(),
        )

    @property
    def road(self) -> Road:
        return Road(CLASS_NAMES[self.grade.currentIndex()], self.speed.value() / 3.6)

    # ------------------------------------------------------------- drawing
    def apply_theme(self) -> None:
        c = colors
        self.body_item.setPen(pg.mkPen(c.mass[0], width=2))
        self.tyre_item.setPen(pg.mkPen(c.mass[1], width=2))
        for lines in self.mode_lines:
            for line in lines:
                line.setPen(pg.mkPen(c.fit, width=1, style=QtCore.Qt.PenStyle.DotLine))
        for item, color in zip(self.trade_items, (c.mode[1], c.mass[0], c.mode[2], c.mode[3])):
            item.setPen(pg.mkPen(color, width=2))
        self.trade_now.apply_theme()
        mark(self.trade_best[0], c.mass[0])
        mark(self.trade_best[1], c.mass[1])
        for item, color in zip(self.damper_items.values(), (c.mass[0], c.mode[2], c.mass[1])):
            item.setPen(pg.mkPen(color, width=2))
        mark(self.damper_mins[Output.BODY], c.mass[0], filled=True)
        mark(self.damper_mins[Output.TYRE], c.mass[1], filled=True)
        self.damper_now.apply_theme()
        self.road_item.setPen(pg.mkPen(c.grey, width=1.5))
        self.acc_item.setPen(pg.mkPen(c.mass[0], width=1))
        self.car_view.apply_theme()
        self.playback.apply_theme()
        self.redraw()

    def redraw(self) -> None:
        car, road = self.car, self.road
        fb, fw = car.modes()
        self.car_info.setText(
            f"Body bounce {sig(fb)} Hz, wheel hop {sig(fw)} Hz; the body's ζ on the suspension {sig(car.body_zeta(), 2)}."
        )
        self.result = r = response(car, road)
        self.body_item.setData(r.f, r.psd[Output.BODY])
        self.tyre_item.setData(r.f, r.psd[Output.TYRE])
        for lines in self.mode_lines:
            for line, fn in zip(lines, (fb, fw)):
                line.setPos(math.log10(fn))
        self.body_plot.setXRange(math.log10(r.f[0]), math.log10(r.f[-1]), padding=0)
        for p, out in ((self.body_plot, Output.BODY), (self.tyre_plot, Output.TYRE)):
            top = float(np.max(r.psd[out]))
            p.setYRange(math.log10(top) - 5, math.log10(top) + 0.3, padding=0)
        lift = r.lift_probability
        self.readout.setText(
            f"RMS: body acceleration <b>{sig(r.rms[Output.BODY])} m/s²</b>, suspension travel "
            f"<b>{fmt(r.rms[Output.TRAVEL], 'm')}</b>, tire load <b>{fmt(r.rms[Output.TYRE], 'N')}</b> "
            f"({sig(100 * r.load_ratio)} % of the static {fmt(r.weight, 'N')}). The tire leaves the road "
            + (f"{sig(100 * lift, 2)} % of the time." if lift > 1e-4 else "almost never.")
            + f" Road: class {road.grade} at {sig(road.speed * 3.6)} km/h."
        )
        self._draw_tab()
        settle_plots(self)

    @coalesce.coalesced
    def _draw_tab(self) -> None:
        i = self.tabs.currentIndex()
        if i == TAB_TRADEOFF:
            self._draw_tradeoff()
        elif i == TAB_DAMPER:
            self._draw_damper()
        elif i == TAB_DRIVE:
            self._draw_drive()

    def _on_damper_dragged(self, damper: float) -> None:
        self.damper.setValue(round(damper))  # redraws, the dot and the line with it

    def _draw_tradeoff(self) -> None:
        car, road, r = self.car, self.road, self.result
        t = tradeoff(car, road, car.spring * np.array(SPRING_FACTORS), DAMPERS)
        for i, item in enumerate(self.trade_items):
            item.setData(t.body[i], t.tyre[i])
        row = SPRING_FACTORS.index(1.0)
        self.trade_now.set_path(t.body[row], t.tyre[row], DAMPERS)
        self.trade_now.place(r.rms[Output.BODY], r.load_ratio, car.damper)
        jb, jt = int(np.argmin(t.body[row])), int(np.argmin(t.tyre[row]))
        self.trade_best[0].setData([t.body[row, jb]], [t.tyre[row, jb]])
        self.trade_best[1].setData([t.body[row, jt]], [t.tyre[row, jt]])
        x = t.body[np.isfinite(t.body)]
        y = t.tyre[np.isfinite(t.tyre)]
        if not self.trade_now.moving:  # held still under the hand while it drags the dot
            self.trade_plot.setXRange(0.0, min(float(np.percentile(x, 95)), 3 * r.rms[Output.BODY]), padding=0.02)
            self.trade_plot.setYRange(0.0, min(float(np.percentile(y, 95)), 3 * r.load_ratio), padding=0.02)
        self.trade_note.setText(
            f"Dot: this car. On its spring, the most comfortable damper (triangle) is "
            f"{DAMPERS[jb]:.0f} N·s/m and the best for grip (square) {DAMPERS[jt]:.0f} N·s/m. Each curve runs "
            "from a soft damper (top) to a firm one (right)."
        )

    def _draw_damper(self) -> None:
        car, road, r = self.car, self.road, self.result
        t = tradeoff(car, road, np.array([car.spring]), DAMPERS)
        values = {Output.BODY: t.body[0], Output.TRAVEL: t.travel[0], Output.TYRE: t.tyre[0]}
        now = {Output.BODY: r.rms[Output.BODY], Output.TRAVEL: r.rms[Output.TRAVEL], Output.TYRE: r.load_ratio}
        for o, item in self.damper_items.items():
            item.setData(DAMPERS, values[o] / now[o])
        for o, dot in self.damper_mins.items():
            j = int(np.argmin(values[o]))
            dot.setData([DAMPERS[j]], [values[o][j] / now[o]])
        self.damper_now.set_value(max(car.damper, float(DAMPERS[0])))
        self.damper_plot.setXRange(math.log10(DAMPERS[0]), math.log10(DAMPERS[-1]), padding=0)
        self.damper_plot.setYRange(0.0, 3.0, padding=0)
        jb, jt = int(np.argmin(values[Output.BODY])), int(np.argmin(values[Output.TYRE]))
        crit = 2 * math.sqrt(car.spring * car.sprung)
        self.damper_note.setText(
            f"Comfort is best at {DAMPERS[jb]:.0f} N·s/m (ζ = {sig(DAMPERS[jb] / crit, 2)}), grip at {DAMPERS[jt]:.0f} "
            f"N·s/m (ζ = {sig(DAMPERS[jt] / crit, 2)}); travel only falls as the damper firms. Dotted: this car's."
        )

    def _draw_drive(self) -> None:
        car, road, r = self.car, self.road, self.result
        d = drive(car, road, DRIVE_S)
        n = int(WINDOW_S / (d.t[1] - d.t[0]))
        self.road_item.setData(d.t[:n], d.road[:n])
        self.acc_item.setData(d.t[:n], d.body[:n])
        self.road_plot.setXRange(0.0, WINDOW_S, padding=0)
        self.car_view.set_record(d.t[:n], d.road[:n], d.body_x[:n], d.wheel_x[:n], road.speed)
        self.playback.set_span(WINDOW_S)
        skip = int(2.0 / (d.t[1] - d.t[0]))  # let the start settle
        rms = {
            Output.BODY: float(np.std(d.body[skip:])),
            Output.TRAVEL: float(np.std(d.travel[skip:])),
            Output.TYRE: float(np.std(d.tyre[skip:])),
        }
        parts = [f"{o.value.lower()} {sig(100 * (rms[o] / r.rms[o] - 1), 2, plus=True)} %" for o in Output]
        self.drive_note.setText(
            f"{DRIVE_S:.0f} s of road (the first {WINDOW_S:.0f} s drawn). The record's RMS "
            "against the PSDs': " + ", ".join(parts) + "."
        )
