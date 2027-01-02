"""The Quarter-car page's Things to try, practice problems, tips and notes (no Qt).

Its trials and problems share the page's state, `view_models/quarter_car.CarState`: a trial sets the road and the
car and starts the drive (a bump laid once it's going, if it has one); a problem's setup does the same at rest.
The numbers each trial's note quotes are the exact PSDs' (`core/quarter_car.response`), which the drive's RMS
values settle to; `tests/test_quarter_car_view.py` drives every trial and checks them.

Working on it: `tests/test_practice.py` checks every problem over 50 seeds; `tests/numbers/test_numbers_quarter_car.py`
the notes' numbers.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.practice import Prediction, Problem, Question, Requirement, at_most, kept, number, pick
from ..core.quarter_car import CLASS_NAMES, CLASSES, TWO_PI, Car, Output, Road, response
from ..view_models.quarter_car import TAB_HALF, TAB_PSD, TAB_TRADE, TRAVEL, TYRE, CarState, car, road
from ..view_models.text import number as sig
from . import quarter_figures
from .links import load_notes, page_link
from .trials_text import trials_html

OPENING = CarState("", "")

TRIALS = (
    CarState(
        "A car on an average road",
        "A quarter of a family car (300 kg of body on 20 kN/m and 1.5 kN·s/m, a 40 kg wheel on a 200 kN/m tire) "
        "at 72 km/h on a class C road. <then>The body bounces at 1.24 Hz and the wheel hops at 11.8 Hz: the PSD tab "
        "builds a hump at each. As it drives, the RMS values settle toward the exact ones: the body's acceleration "
        "1.48 m/s², the suspension's travel 10.7 mm, and the tire's load swinging by 23.9 % of its static load.",
    ),
    CarState(
        "Rougher and faster",
        "Each ISO class is four times the last's PSD, so twice its RMS, and the road's velocity is white with a "
        "PSD in proportion to <m>v</m>, so the RMS grows as <m>√v</m>. Class D at 108 km/h: <then>3.63 m/s², and the "
        "tire's load swings by 58.6 % of its static load: were it free to, it would leave the road 4.39 % of the "
        "time.",
        grade="D",
        kmh=108.0,
    ),
    CarState(
        "A softer damper",
        "The damper at 830 N·s/m, the best for comfort on this spring (<m>ζ</m> = 0.169 on the body): 1.36 m/s², "
        "better than 1.48. But the wheel hop is now lightly damped: the tire's load swings by 29 %, and the "
        "suspension travels 14.4 mm.",
        damper=830.0,
        tab=TAB_TRADE,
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
                "The other way round: softening takes the harshness out, so comfort improves, but it lets the wheel "
                "hop, worsening grip.",
                "A softer damper passes less of the road's harshness to the body: comfort improves; it's grip that "
                "suffers.",
                "The damper is the conflict: softer lets the body ride more gently, but it also lets the wheel hop "
                "more freely, so the tire's load swings more.",
                "",
            ),
        ),
    ),
    CarState(
        "A firmer damper",
        "The damper at 2.34 kN·s/m, near the best for the tire's grip (<m>ζ</m> = 0.478): its load swings by "
        "22.7 %, while the body's acceleration rises to 1.72 m/s². No damper is best for both: the classic "
        "conflict, the Trade-off tab's curve.",
        damper=2340.0,
        tab=TAB_TRADE,
        predict=Prediction(
            "The damper firmed up from 1.5 to 2.34 kN·s/m. What happens to comfort, and to the tire's grip?",
            (
                "Comfort worsens, grip improves",
                "Both worsen",
                "Both improve",
                "Comfort improves, grip worsens",
            ),
            0,
            why=(
                "",
                "A firmer damper holds the wheel to the road: the tire's load swings less. It's comfort that pays.",
                "A firmer damper passes more of the road to the body: its acceleration rises. Only grip improves.",
                "That's softening it. Firmed up, it passes more of the road to the body and holds the wheel down "
                "better.",
            ),
        ),
    ),
    CarState(
        "A softer spring",
        "The spring halved to 10 kN/m: <then>the body bounces at 0.897 Hz and its acceleration falls to 1.35 m/s² at "
        "the same damper (the Trade-off tab's curves move left as the spring softens). The price is sag: the "
        "body sits 294 mm down on its spring, twice as far, so a soft car needs room to move and springs that "
        "level themselves, as luxury cars' air springs do.",
        spring=10.0,
    ),
    CarState(
        "A heavier wheel",
        "The unsprung mass up from 40 to 60 kg (heavier wheels, a solid axle): the wheel hops at 9.65 Hz, and "
        "the tire's load swings by 26.4 % instead of 23.9 %. Unsprung mass costs grip, which is why racing cars "
        "chase light wheels and inboard brakes.",
        unsprung=60.0,
        channel=TYRE,
        predict=Prediction(
            "The wheel up from 40 to 60 kg (heavier wheels, a solid axle). What happens to the tire's grip?",
            ("It stays the same", "It improves", "It worsens"),
            2,
            why=(
                "Unsprung mass moves the wheel hop, and with it the swing in the tire's load.",
                "A heavier wheel is harder for the tire to keep on the road: it hops lower and harder, and the "
                "tire's load swings more.",
                "",
            ),
        ),
    ),
    CarState(
        "A bump",
        "A smooth class A road at 36 km/h, and a 5 cm bump laid ahead. <then>The wheel rides over it on its tire, "
        "ringing briefly at its hop; the body rises less, later, and floats down at its own bounce, over a few "
        "swings. The trace keeps it: the road, the wheel and the body, each the height of the thing drawn.",
        grade="A",
        kmh=36.0,
        channel=TRAVEL,
        bump=0.05,
    ),
    CarState(
        "Half a car",
        "The body as a beam on two wheels, a wheelbase of 2.6 m: <then>its dynamic index <m>r²/ab</m> is 1, so each end "
        "bounces on its own spring, 1.19 Hz at the front and 1.40 Hz at the rear (the Half car tab). The rear "
        "wheel meets each bump 0.13 s after the front. At 3.85 Hz the road lifts one end as it drops the other and "
        "the body only pitches; at 7.69 Hz it lifts both together and the body only bounces.",
        half=True,
        tab=TAB_HALF,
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
        f"A class {grade} road (G<sub>d</sub>(n₀) = {sig(gd0 * 1e6, 6)}×10⁻⁶ m³, n₀ = 0.1 cycles/m) driven at "
        f"{sig(kmh, 6)} km/h. What is its height's PSD in time at {sig(f, 6)} Hz?",
        1e6 * G,
        f"G<sub>d</sub>(n) = G<sub>d</sub>(n₀)(n/n₀)<sup>−2</sup>, and at v = {number(v)} m/s a frequency f is n = f/v, "
        f"so G<sub>z</sub>(f) = G<sub>d</sub>(f/v)/v = G<sub>d</sub>(n₀) n₀² v/f² = {sig(gd0 * 1e6, 6)}×10⁻⁶ × 0.01 × "
        f"{number(v)}/{sig(f, 6)}² = {number(1e6 * G)} mm²/Hz.",
        unit="mm²/Hz",
        setup=dict(grade=grade, kmh=float(kmh), tab=TAB_PSD),
    )


def _rougher_faster(rng: np.random.Generator) -> Question:
    steps, times = int(pick(rng, (1, 2))), pick(rng, (2, 4, 9))
    factor = 2**steps * math.sqrt(times)
    grade = CLASS_NAMES[2 + steps]
    return Question(
        f"A car on a class C road goes onto a class {grade} road ({steps} class{'es' if steps > 1 else ''} rougher) "
        f"at {sig(times, 6)} times the speed. By what factor does its RMS body acceleration grow?",
        factor,
        f"Each class has four times the last's PSD, twice its RMS: × {sig(2**steps, 6)}. The road's PSD in time grows "
        f"as v (its velocity is white, of intensity ∝ v), so the RMS as √v: × √{sig(times, 6)} = "
        f"{number(math.sqrt(times))}. Together × {number(factor)}, the car's transfer unchanged.",
        unit="times",
        tolerance=0.01,
        setup=dict(grade=grade, kmh=36.0 * times),
    )


def _bounce(rng: np.random.Generator) -> Question:
    ms, ks, kt = pick(rng, (250, 300, 400, 500)), pick(rng, (15, 20, 30, 40)), pick(rng, (150, 200, 250))
    keff = ks * kt / (ks + kt) * 1e3
    f = math.sqrt(keff / ms) / TWO_PI
    return Question(
        f"A quarter-car's body is {sig(ms, 6)} kg on a {sig(ks, 6)} kN/m spring, over a {sig(kt, 6)} kN/m tire. "
        "Roughly where does it bounce?",
        f,
        f"The wheel is light, so the body sits on the spring and the tire in series: k = k<sub>s</sub>k<sub>t</sub>/"
        f"(k<sub>s</sub> + k<sub>t</sub>) = {number(keff / 1e3)} kN/m, and f = √(k/m<sub>s</sub>)/2π = {number(f)} Hz.",
        unit="Hz",
        setup=dict(sprung=float(ms), spring=float(ks), tyre=float(kt)),
    )


def _wheel_hop(rng: np.random.Generator) -> Question:
    mu, ks, kt = pick(rng, (30, 40, 50, 60)), pick(rng, (15, 20, 30)), pick(rng, (150, 200, 250))
    f = math.sqrt((ks + kt) * 1e3 / mu) / TWO_PI
    return Question(
        f"A {sig(mu, 6)} kg wheel between a {sig(ks, 6)} kN/m suspension spring and a {sig(kt, 6)} kN/m tire, under a "
        "heavy body. Roughly where does it hop?",
        f,
        f"The body barely moves at that frequency, so the wheel bounces on both springs at once: "
        f"f = √((k<sub>s</sub> + k<sub>t</sub>)/m<sub>u</sub>)/2π = √({number((ks + kt) * 1e3)}/{sig(mu, 6)})/2π = "
        f"{number(f)} Hz.",
        unit="Hz",
        setup=dict(unsprung=float(mu), spring=float(ks), tyre=float(kt)),
    )


def _body_zeta(rng: np.random.Generator) -> Question:
    ms, ks, c = pick(rng, (250, 300, 400)), pick(rng, (15, 20, 30)), pick(rng, (800, 1200, 1500, 2500))
    zeta = Car(sprung=ms, spring=ks * 1e3, damper=c).body_zeta()
    return Question(
        f"A {sig(ms, 6)} kg body on a {sig(ks, 6)} kN/m spring and a {sig(c, 6)} N·s/m damper. What is its damping "
        "ratio on the suspension (the wheel held)?",
        zeta,
        f"ζ = c/(2√(k<sub>s</sub>m<sub>s</sub>)) = {sig(c, 6)}/(2√({number(ks * 1e3)} × {sig(ms, 6)})) = "
        f"{number(zeta)}.",
        tolerance=0.01,
        setup=dict(sprung=float(ms), spring=float(ks), damper=float(c)),
    )


def _sag(rng: np.random.Generator) -> Question:
    ms, ks = pick(rng, (250, 300, 400, 500)), pick(rng, (10, 15, 20, 30))
    sag = ms * 9.81 / (ks * 1e3)
    return Question(
        f"A {sig(ms, 6)} kg body sits on a {sig(ks, 6)} kN/m suspension spring. How far does it sag under its weight?",
        1000 * sag,
        f"δ = m<sub>s</sub>g/k<sub>s</sub> = {sig(ms, 6)} × 9.81/{number(ks * 1e3)} = {number(1000 * sag)} mm. A "
        "softer spring is more comfortable but sags further.",
        unit="mm",
        tolerance=0.01,
    )


def _lift(rng: np.random.Generator) -> Question:
    ratio = pick(rng, (0.3, 0.4, 0.5, 0.6))
    share = 100 * 0.5 * math.erfc(1 / (math.sqrt(2) * ratio))
    return Question(
        f"A tire's dynamic load is Gaussian, its RMS {sig(100 * ratio, 6)} % of the static load. What percentage of "
        "the time is the tire off the road?",
        share,
        f"It leaves the road when the dynamic load falls below −W: W/σ = {number(1 / ratio)} standard deviations "
        f"down, a fraction Φ(−{number(1 / ratio)}) = ½ erfc({number(1 / ratio)}/√2) = {number(share)} % of the time.",
        unit="%",
        tolerance=0.02,
    )


def _hard_damper(rng: np.random.Generator) -> Question:
    return Question(
        "The family car's damper is stiffened from 1.5 to 2.5 kN·s/m. What happens to comfort and grip?",
        0,
        "Comfort worsens (the body's acceleration rises from 1.48 to 1.76 m/s²) and grip improves a little (the "
        "tire's load swings by 22.7 % of its static load, not 23.9 %): the wheel hop is better damped, at the body's "
        "cost. Past about 2.5 kN·s/m grip worsens again (23.1 % at 3 kN·s/m).",
        choices=(
            "Comfort worsens, grip improves",
            "Both improve",
            "Both worsen",
            "Comfort improves, grip worsens",
        ),
        why=(
            "",
            "The damper is the conflict: harder damps the wheel's hop, but it also passes more of the road's "
            "harshness to the body.",
            "A harder damper damps the wheel's hop: grip improves, here from 23.9 to 22.7 % of the static load; it's "
            "comfort that suffers.",
            "That's a softer damper. Stiffening it damps the wheel's hop, helping grip, but passes more of the road's "
            "harshness to the body.",
        ),
        setup=dict(damper=2500.0, tab=TAB_TRADE),
        predict=True,
    )


def _heavy_wheel(rng: np.random.Generator) -> Question:
    return Question(
        "The car's wheel gets heavier, 40 to 60 kg (a solid axle). What happens to its grip?",
        0,
        "It worsens: the wheel hops lower and harder (9.65 Hz, not 11.8), and the tire's load swings by 26.4 % of "
        "its static load, not 23.9 %. Unsprung mass costs grip.",
        choices=("It worsens", "It improves", "It stays the same"),
        why=(
            "",
            "A heavier wheel is harder for the tire to keep on the road: it hops lower and harder, and the tire's "
            "load swings more.",
            "Unsprung mass moves the wheel hop (9.65 Hz, not 11.8), and with it the swing in the tire's load.",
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
        setup=dict(kmh=144.0),
        predict=True,
    )


def _pitch_only(rng: np.random.Generator) -> Question:
    L, kmh = pick(rng, (2.4, 2.6, 2.8, 3.0)), pick(rng, (36, 54, 72, 90, 108))
    v = kmh / 3.6
    f = v / (2 * L)
    return Question(
        f"A car of wheelbase {sig(L, 6)} m drives a rough road at {sig(kmh, 6)} km/h. At what lowest frequency does "
        "the road drive its body's pitch alone, and none of its bounce?",
        f,
        f"The rear wheel meets the road τ = L/v = {sig(L, 6)}/{number(v)} = {number(L / v)} s after the front. Bounce "
        f"is driven by the mean of the two inputs, |cos πfτ| of the front's, nil first at f = 1/2τ = v/2L = "
        f"{number(f)} Hz: one wheel on a crest, the other in a trough.",
        unit="Hz",
        setup=dict(half=True, kmh=float(kmh), tab=TAB_HALF),
    )


def _damper_spec(rng: np.random.Generator) -> Question:
    grade = CLASS_NAMES[int(pick(rng, (1, 2, 3)))]
    kmh = float(pick(rng, (54, 72, 90)))
    cd = pick(rng, (1000, 1200, 1500, 1800, 2000))
    base = Car()
    r = response(Car(damper=cd), Road(grade, kmh / 3.6))
    most_body = float(f"{1.02 * r.rms[Output.BODY]:.3g}")
    most_tyre = float(f"{102 * r.load_ratio:.3g}")

    def goal(t: CarState):
        now = response(car(t), road(t))
        return (
            Requirement(f"A class {grade} road", f"class {t.grade}", t.grade == grade),
            kept("The speed", t.kmh, kmh, "km/h"),
            kept("The body", t.sprung, base.sprung, "kg"),
            kept("The wheel", t.unsprung, base.unsprung, "kg"),
            kept("The spring", t.spring, base.spring / 1e3, "kN/m"),
            kept("The tire", t.tyre, base.tyre / 1e3, "kN/m"),
            Requirement("The quarter car", "the half car" if t.half else "the quarter car", not t.half),
            at_most("The body's RMS acceleration", now.rms[Output.BODY], most_body, "m/s²"),
            at_most("The tire load's RMS", 100 * now.load_ratio, most_tyre, "% of static"),
        )

    return Question(
        f"The family car (300 kg body, 40 kg wheel, 20 kN/m spring, 200 kN/m tire) at {sig(kmh, 6)} km/h on a class "
        f"{grade} road. Choose its damper so that the body's RMS acceleration is at most {number(most_body)} m/s² and "
        f"the tire's load swings by at most {number(most_tyre)} % of its static load, RMS.",
        0,
        f"A softer damper helps comfort and a firmer one grip, so the two limits leave a window between them. "
        f"{sig(cd, 6)} N·s/m gives {number(r.rms[Output.BODY])} m/s² and {number(100 * r.load_ratio)} %; the "
        "Trade-off tab shows how each moves either side of it.",
        setup=dict(grade=grade, kmh=kmh, damper=300.0, tab=TAB_TRADE),
        goal=goal,
        design=dict(grade=grade, kmh=kmh, damper=float(cd), tab=TAB_TRADE),
    )


PROBLEMS = tuple(
    Problem(
        key,
        title,
        "quarter_car_page",
        f"See {page_link('quarter_car_page', anchor, section)}.",
        make,
        figure={"road": "", "wheelbase": "fig:wheelbase"}.get(anchor, "fig:quarter"),  # the car, or its wheelbase
    )
    for key, title, anchor, section, make in (
        ("road-psd", "A road's PSD in time", "road", "A road as a random input", _road_psd),
        ("rougher-faster", "Rougher and faster", "road", "A road as a random input", _rougher_faster),
        ("bounce", "Body bounce", "quarter-car", "The quarter-car", _bounce),
        ("wheel-hop", "Wheel hop", "quarter-car", "The quarter-car", _wheel_hop),
        ("body-zeta", "The body's damping", "conflict", "The conflict", _body_zeta),
        ("sag", "Sag", "conflict", "The conflict", _sag),
        ("lift", "The tire off the road", "quarter-car", "The quarter-car", _lift),
        ("soft-damper", "Predict: a harder damper", "conflict", "The conflict", _hard_damper),
        ("heavy-wheel", "Predict: a heavier wheel", "conflict", "The conflict", _heavy_wheel),
        ("faster", "Predict: four times as fast", "road", "A road as a random input", _faster),
        ("pitch-only", "Pitch without bounce", "wheelbase", "Wheelbase filtering", _pitch_only),
        ("damper-spec", "Spec: a damper for comfort and grip", "conflict", "The conflict", _damper_spec),
    )
)

TIPS = {
    "grade": "<p>ISO 8608's road class: A (very good) to H (very poor), each with four times the last's "
    "displacement PSD. A change lays the new class from the end of the road ahead.</p>",
    "kmh": "<p>The car's speed: the road's PSD in space becomes a PSD in time, growing as the speed.</p>",
    "bump": "<p>Lay a 5 cm bump, 50 cm long, at the end of the road ahead: the car meets it in a moment.</p>",
    "sprung": "<p>The body's share on this wheel (the half car's body is twice it). Drag the body's corner too.</p>",
    "unsprung": "<p>The wheel, tire, brake and part of the axle and suspension. Drag the wheel's corner too.</p>",
    "spring": "<p>The suspension spring, at the wheel (the half car's front; its rear is this times the Rear "
    "spring). Drag the spring too.</p>",
    "damper": "<p>The suspension damper, at the wheel (each of the half car's). Drag the damper too.</p>",
    "tyre": "<p>The tire's vertical stiffness.</p>",
    "half": "<p>Half a car: the body bounces and pitches over a front wheel and a rear one, 2.6 m apart, the "
    "rear wheel on the front's road a moment later. Switched as it drives, set down at rest.</p>",
    "index": "<p>The dynamic index r²/ab: the body's pitch inertia over m times the axles' distances from its "
    "center of mass. At 1 each end bounces on its own spring.</p>",
    "rear": "<p>The half car's rear spring over its front: above 1 the front is the softer, as Olley's flat ride "
    "has it.</p>",
    "channel": "<p>The output whose PSD the tab builds.</p>",
    "theory": "<p>Draw the exact PSD, |H|² times the road's, over the drive's estimate.</p>",
}
CAR_TIP = (
    "<p>The car driving, live: the road behind and ahead goes by under the tire; the wheel rides on the tire and "
    "the body on the suspension. Heights are exaggerated, all alike.</p>"
    "<p><b>Drag the grips</b> as it drives: the body's corner (heavier), the wheel's (heavier), the spring and "
    "the damper (up: stiffer). The motion carries on by the physics.</p>"
)
FORCES_TIP = (
    "<p>The forces on the body from the suspension, measured from rest (its weight and the springs' static share "
    "cancel): the spring's −kₛs and the damper's −cₛṡ, s the suspension's stretch; their sum is the body's mass "
    "times its acceleration. On the half car, each at its axle.</p>"
)
TRACE_TIP = (
    "<p>The last few seconds: the road under the front wheel, the wheel and the body, each the height of the "
    "thing drawn, in mm. A tick marks a change.</p>"
)
PSD_TIP = (
    "<p>The output's PSD, built as the car drives: Hann blocks averaged since the last change (Welch's method). "
    "Dotted: the car's natural frequencies.</p>"
)
TRADE_TIP = (
    "<p>The RMS body acceleration (comfort) against the tire load's RMS over its static load (grip), worked out: "
    "a curve per spring, the damper rising along it. Lower left is better. The dot is this car; the ring, the "
    "drive's own values so far.</p>"
)
HALF_TIP = (
    "<p>How much of the road reaches the body's bounce (the two wheels' inputs' mean) and its pitch (their "
    "difference), the rear wheel's a wheelbase behind the front's. Dotted: the body's two modes.</p>"
)

NOTES_HTML = load_notes("quarter_car", figures=quarter_figures.FIGURES, trials=trials_html(TRIALS))
