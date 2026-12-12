"""Shock and earthquakes' course content (#478 Phase 5): its Things to try, practice problems, tips and notes, without
Qt (`tests/test_qt_free.py`).

Each trial is a `view_models/shock.ShockState`: a shot fired on the table at once. The pulses' trials leave the
building and the pulse's duration to the page's (the Simulation chain); the earthquakes' stand Seismic's five-story
building on it. Every number in a note is the live run's, checked by `tests/test_shock_view.py`.
"""

from __future__ import annotations

import functools
import math

import numpy as np

from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded
from ..core.random_vibration import G
from ..core.seismic import building
from ..core.shock import Pulse, Rule, Shape, record, sample_rate, srs
from ..view_models.chain_state import elements
from ..view_models.shock import TAB_BUILDING, TAB_DESIGN, TAB_SPECTRUM, ShockState
from ..view_models.text import number as sig
from . import maths, shock_figures
from .links import load_notes, page_link

Q = 10.0  # the row's, by custom
_FIVE = elements(building(5))  # Seismic's building: five 10 t floors on 5 MN/m stories, ζ₁ 5 %
FIVE_M, FIVE_K, FIVE_C = _FIVE["masses"], _FIVE["springs"], _FIVE["dampers"]

TRIALS = (
    ShockState(
        "Half-sine",
        "A 10 g, 100 ms half-sine fired on the table under twelve oscillators from 1 to 100 Hz, at <m>Q</m> = 10. The "
        "stiff ones follow the table (10.1 g at 100 Hz); the one near <m>fT</m> = 0.8 takes the most, 16.5 g at 8.1 Hz, "
        "1.65 × the table's peak; the soft ones take the pulse as a blow, <m>Δv</m> = 6.24 m/s, and swing after it "
        "(3.69 g at 1 Hz, residual).",
    ),
    ShockState(
        "Terminal-peak sawtooth",
        "Rising slowly, dropping at once. The drop sets the stiffer oscillators ringing, so the top of the spectrum "
        "stays near the pulse's peak (1.03 × at 18.7 Hz) and its hump is low, 1.14 × at 5.3 and 8.1 Hz, against the "
        "half-sine's 1.65 ×: the same peak and duration, half the area.",
        shape=Shape.TERMINAL_PEAK,
    ),
    ShockState(
        "Light damping, Q = 50",
        "The half-sine at <m>Q</m> = 50: the spectrum hardly changes, 1.74 × at 8.1 Hz against 1.65 ×. A shock is over "
        "before the damping has acted on the first peak; a steady sine's resonance would rise five times.",
        q=50.0,
        predict=Prediction(
            "The half-sine's spectrum peaked at 1.65 × the pulse at Q = 10. What does it peak at with Q = 50?",
            ("Less", "About √5 times as much", "About five times as much", "Hardly more"),
            3,
            why=(
                "Less damping can't lower the peak; it barely raises it, as the shock is over before damping acts.",
                "Damping hardly touches the first swing a shock sets off, whatever the Q: the peak barely moves.",
                "That's a steady sine's resonance, which builds over many cycles. A shock is over before the damping "
                "has acted on the first peak.",
                "",
            ),
        ),
    ),
    ShockState(
        "A component on the last mass",
        "The row moved to the last mass: what shakes it now is that floor, ringing at the building's modes (1.11, "
        "3.18, 4.88 and 5.98 Hz). The 1 Hz oscillator, near mode 1, takes 22.3 g from the 10 g shot, six times what it "
        "took on the table; the stiff ones follow the floor, 9.1 g. A component is specified by the spectrum where it's "
        "mounted, not at the base.",
        mount=4,
        picked=0,
    ),
    ShockState(
        "Modes combined",
        "The building is a row of oscillators too: each mode one at its own <m>f</m> and <m>ζ</m>, driven by "
        "<m>Γ</m> times the table. Mode 1 carries 89 % of the mass. From the spectrum the base shear is 197 N by ABS, "
        "186 by NRL, 154 by SRSS (CQC the same, the modes far apart); the run's is 135 N. Each mode's peak is its "
        "largest, but they come at different moments, so even the root of the squares is over here.",
        tab=TAB_BUILDING,
        predict=Prediction(
            "ABS adds every mode's peak base shear from the spectrum. Against the run's own base shear, what does "
            "ABS give?",
            ("Too little", "About the same", "Too much"),
            2,
            ordered=True,
            why=(
                "Adding every mode's peak is the most they could give together, never less than what they do.",
                "ABS assumes every mode peaks at the same moment with the same sign; they don't, so it overestimates.",
                "",
            ),
        ),
    ),
    ShockState(
        "Soft soil",
        "A five-story building (10 t floors on 5 MN/m stories, <m>T<sub>1</sub></m> = 0.99 s) under a record "
        "matched to the code's spectrum at 0.3 g. On ground C its base shear in the run is 208 kN (230 by CQC from the "
        "spectrum). On ground D the plateau runs on to <m>T<sub>C</sub></m> = 0.8 s, near the building's period, and "
        "<m>S</m> rises to 1.35: 341 kN in the run, 357 from the spectrum.",
        ground=3,
        tab=TAB_DESIGN,
        quake=True,
        speed=1.0,
        masses=FIVE_M,
        springs=FIVE_K,
        dampers=FIVE_C,
        predict=Prediction(
            "The five-story building (T₁ = 0.99 s) moved from ground type C to D, the same a<sub>g</sub>. What does its "
            "base shear do?",
            (
                "It falls",
                "It stays the same",
                "It rises a little, as S does (1.15 to 1.35)",
                "It rises by more than half",
            ),
            3,
            ordered=True,
            why=(
                "Softer ground amplifies the shaking: S rises, and the plateau runs on to T<sub>C</sub> = 0.8 s.",
                "The ground type sets S and the spectrum's corners, and on D both work against this building.",
                "S alone would give 17 %. The plateau also runs on, to T<sub>C</sub> = 0.8 s, close to T₁ = 0.99 s.",
                "",
            ),
        ),
    ),
    ShockState(
        "A soft story",
        "The first story a fifth as stiff, 1 MN/m (an open ground floor): <m>T<sub>1</sub></m> = 1.58 s, further down "
        "the spectrum, so the base shear falls to 98 kN. But the first story drifts 98 mm against 42 mm, 68 % of the "
        "roof's 145 mm: the building's sway in one story, which is where it yields and fails.",
        tab=TAB_BUILDING,
        quake=True,
        speed=1.0,
        masses=FIVE_M,
        springs=(1e6,) + FIVE_K[1:],
        dampers=FIVE_C,
    ),
    ShockState(
        "Base isolation",
        "The five stories on a 10 t slab on bearings of 300 kN/m at 15 % damping: the whole building's period 2.94 s, "
        "past the spectrum's plateau. The story above the bearings carries 51 kN against 208 kN fixed to the ground, "
        "and drifts 10 mm against 42 mm; the bearings move 188 mm.",
        bearings=True,
        tab=TAB_BUILDING,
        quake=True,
        speed=1.0,
        masses=FIVE_M,
        springs=FIVE_K,
        dampers=FIVE_C,
    ),
)
OPENING = TRIALS[0]

TIPS = {
    "input": "<p>What's fired on the table. <b>Classical</b> pulses, as shock tests specify them: half-sine, "
    "haversine, the two sawtooths, a trapezoid, a square. <b>Earthquake</b>: a ground motion matched to a code's "
    "design spectrum (the Design tab's).</p>",
    "peak": "<p>The pulse's peak acceleration, in g.</p>",
    "duration": "<p>The pulse's duration T. The spectrum's shape depends on f T: the row spans f T from 0.1 to 10.</p>",
    "q": "<p>The oscillators' Q = 1/2ζ, the same for every one. Shock specifications use Q = 10 (ζ = 5 %).</p>",
    "pga": "<p>The earthquake's peak ground acceleration a<sub>g</sub> on rock, in g.</p>",
    "ground": "<p>The ground type: it sets the design spectrum's amplification S and its corners.</p>",
    "record": "<p>Which of the seven records matched to the design spectrum is fired.</p>",
    "mount": "<p>Where the row of oscillators stands: on the table, or on a floor of the building (a component "
    "mounted there).</p>",
    "bearings": "<p>Stand the building on a slab on soft bearings, as heavy as a floor, 6 % as stiff as a story, at "
    "15 % damping: base isolation.</p>",
    "fire": "<p>Fire the shot on the table now, whatever it's doing: the row's peaks start again.</p>",
    "picked": "<p>The oscillator the free body and the trace show. Click a reed to pick it.</p>",
    "rule": "<p>How the Building tab combines the modes' peaks: ABS (their sum), SRSS (the root of their squares), NRL "
    "(the largest plus the root of the others' squares) or CQC (with each pair's correlation).</p>",
    "split": "<p>Show the primary spectrum (the peaks while the shot lasts) and the residual one (after it).</p>",
    "tripartite": "<p>Show the pseudo-velocity ω |z|max on log axes: four-way paper's.</p>",
}
TABLE_TIP = (
    "<p>The shaking table, drawn riding with it: the building's floors swaying on it, the row of oscillators as reeds, "
    "each bent in proportion to its spring's force. A reed turns solid once its peak is reached. Drag a floor sideways "
    "to change its story's stiffness; click a reed to pick it.</p>"
)
TRACE_TIP = "<p>The picked oscillator's absolute acceleration since the shot, the table's behind it (gray).</p>"
DOTS_TIP = (
    "<p>The shock response spectrum as the row builds it: each oscillator's largest absolute acceleration so far "
    "(hollow while it could still grow, solid once reached), against its frequency. Dotted: the building's modes.</p>"
)
FORCES_TIP = "<p>The forces on the picked oscillator's mass (1 kg): its spring's and its damper's. Their net is its absolute acceleration.</p>"
SPECTRUM_TIP = (
    "<p>The whole spectrum of the shot at the row's Q, worked out from its record: what the row's dots land on. "
    "Dashed: the shot's peak (the stiff oscillators' asymptote) and 2π f Δv (the soft ones').</p>"
)
BUILDING_TIP = (
    "<p>Each story's largest shear in the run (bars) against the modes' peaks from the spectrum combined by the rule "
    "(line).</p>"
)
DESIGN_TIP = (
    "<p>The code's design spectrum for the ground and a<sub>g</sub> (solid), the mean of the seven records matched "
    "to it (dashed), and the building's modes on it.</p>"
)

NOTES_HTML = load_notes(
    "shock",
    figures=shock_figures.FIGURES,
    trials="<ol>" + "".join(f"<li><b>{t.name}.</b> {maths.markup(t.note)}</li>" for t in TRIALS) + "</ol>",
)


# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
AREA = {Shape.HALF_SINE: 2 / math.pi, Shape.HAVERSINE: 0.5, Shape.TERMINAL_PEAK: 0.5, Shape.SQUARE: 1.0}
UNIFORM = dict(masses=(1.0,) * 4, springs=(400.0,) * 4, dampers=(2.0,) * 4)  # the default chain


def _peak_srs(pulse: Pulse, f: np.ndarray, q: float = Q) -> np.ndarray:
    """The maximax (g) of the pulse's SRS at f, at Q."""
    rec = record(pulse, sample_rate(pulse, float(np.max(f))))
    return srs(rec, f, 1 / (2 * q)).maximax / G


@functools.cache
def _half_sine_peak() -> tuple[float, float]:
    """(f T, SRS over the pulse's peak) where a half-sine's spectrum peaks, at Q = 10."""
    x = np.linspace(0.6, 1.1, 101)
    s = _peak_srs(Pulse(Shape.HALF_SINE, 1.0, 1.0), x)
    i = int(np.argmax(s))
    return float(x[i]), float(s[i])


def _velocity_change(rng: np.random.Generator) -> Question:
    shape = (Shape.HALF_SINE, Shape.HAVERSINE, Shape.TERMINAL_PEAK, Shape.SQUARE)[int(rng.integers(4))]
    A, T = pick(rng, (10, 20, 50, 100)), pick(rng, (5, 6, 11, 20))
    dv = AREA[shape] * A * G * T / 1000
    area = {Shape.HALF_SINE: "2AT/π", Shape.SQUARE: "AT"}.get(shape, "AT/2")
    return Question(
        f"A {shape.value.lower()} pulse, {sig(A, 6)} g for {sig(T, 6)} ms. What velocity change does it give the base?",
        dv,
        f"Δv is the pulse's area, {area}: A = {sig(A, 6)} × 9.807 = {number(A * G)} m/s², T = {sig(T / 1000, 6)} s, so Δv = "
        f"{number(dv)} m/s.",
        unit="m/s",
        setup=dict(shape=shape, peak=A, duration=T),
    )


def _soft_asymptote(rng: np.random.Generator) -> Question:
    A, T = pick(rng, (10, 20, 50)), pick(rng, (5, 10, 20))
    f = pick(rng, (0.25, 0.5, 1)) * 10 / T  # f T = 0.0025 to 0.01
    dv = 2 * A * G * T / 1000 / math.pi
    peak = (2 * math.pi) * f * dv / G
    page = float(_peak_srs(Pulse(Shape.HALF_SINE, A, T / 1000), np.array([f]))[0])
    return Question(
        f"A {sig(A, 6)} g, {sig(T, 6)} ms half-sine. What peak acceleration does a soft oscillator at {number(f)} Hz see, by the "
        "spectrum's low-frequency asymptote?",
        peak,
        f"f T = {number(f * T / 1000)} ≪ 1: it takes the pulse as an impulse, Δv = 2AT/π = {number(dv)} m/s, and "
        f"rings at ω Δv = 2π × {number(f)} × {number(dv)} = {number(peak * G)} m/s², {number(peak)} g. (The page, "
        f"at Q = 10, reads {number(page)} g: the damping takes e<sup>−ζπ/2</sup> off before the first peak.)",
        unit="g",
        setup=dict(peak=A, duration=float(T)),
    )


def _rattle_space(rng: np.random.Generator) -> Question:
    A, T = pick(rng, (10, 20)), pick(rng, (5, 10, 20))
    f = pick(rng, (1, 2)) * 10 / T  # f T = 0.01 or 0.02
    dv = 2 * A * G * T / 1000 / math.pi
    z = dv / ((2 * math.pi) * f)
    return Question(
        f"A soft mount at {number(f)} Hz on a base given a {sig(A, 6)} g, {sig(T, 6)} ms half-sine. About how far does its spring "
        "stretch?",
        1000 * z,
        f"The mount stays put while the base moves off at Δv = 2AT/π = {number(dv)} m/s, then rings at that speed: "
        f"|z| = Δv/ω = {number(dv)}/(2π × {number(f)}) = {number(1000 * z)} mm, the rattle space it needs (the "
        "tripartite plot's flat left end; at Q = 10 the damping takes a few percent off its first swing).",
        unit="mm",
        setup=dict(peak=A, duration=float(T), tab=TAB_SPECTRUM),
    )


def _hardest_hit(rng: np.random.Generator) -> Question:
    T = pick(rng, (2, 5, 6, 11, 20))
    x, _ = _half_sine_peak()
    return Question(
        f"A {sig(T, 6)} ms half-sine, Q = 10. A component of which natural frequency does it hit hardest?",
        1000 * x / T,
        f"A half-sine's spectrum peaks at f T ≈ {number(x)}, an oscillator whose period is a little longer than the "
        f"pulse: f = {number(x)}/{sig(T / 1000, 6)} s = {number(1000 * x / T)} Hz.",
        unit="Hz",
        tolerance=0.05,
        setup=dict(duration=float(T)),
    )


def _component_force(rng: np.random.Generator) -> Question:
    m, S = pick(rng, (0.2, 0.5, 2, 5)), pick(rng, (15, 30, 80, 150))
    F = m * S * G
    return Question(
        f"A {sig(m, 6)} kg component's natural frequency is where a shock's SRS reads {sig(S, 6)} g. What peak force does its "
        "mount carry?",
        F,
        f"The SRS is the mass's peak absolute acceleration, and the mount's spring and damper push it there: "
        f"F = m × SRS = {sig(m, 6)} × {sig(S, 6)} × 9.807 = {number(F)} N.",
        unit="N",
    )


def _combine(rng: np.random.Generator) -> Question:
    a, b, c = pick(rng, (3, 4, 5, 6)), pick(rng, (1.5, 2, 2.5)), pick(rng, (0.5, 1))
    rule = (Rule.ABS, Rule.SRSS, Rule.NRL)[int(rng.integers(3))]
    value = {
        Rule.ABS: a + b + c,
        Rule.SRSS: math.sqrt(a * a + b * b + c * c),
        Rule.NRL: a + math.sqrt(b * b + c * c),
    }[rule]
    how = {
        Rule.ABS: f"ABS adds them: {sig(a, 6)} + {sig(b, 6)} + {sig(c, 6)}",
        Rule.SRSS: f"SRSS is √({sig(a, 6)}² + {sig(b, 6)}² + {sig(c, 6)}²)",
        Rule.NRL: f"NRL is the largest plus the root of the others' squares: {sig(a, 6)} + √({sig(b, 6)}² + {sig(c, 6)}²)",
    }[rule]
    return Question(
        f"Three modes' peak terms at a mass, φΓ times the SRS at each mode: {sig(a, 6)}, {sig(b, 6)} and {sig(c, 6)} g. What peak "
        f"does the {rule.value} rule give?",
        value,
        f"{how} = {number(value)} g.",
        unit="g",
        setup=dict(**UNIFORM, tab=TAB_BUILDING),
    )


def _more_q(rng: np.random.Generator) -> Question:
    return Question(
        "A half-sine's spectrum at Q = 10 peaks at 1.65 × the pulse's peak. What does it peak at with Q = 50?",
        0,
        "Hardly more, 1.74 ×: the shock is over before the damping has acted on the primary peak. A steady sine's "
        "resonance would be five times higher.",
        choices=("Hardly more", "About five times as much", "About √5 times as much", "Less"),
        why=(
            "",
            "That's a steady sine's resonance, which builds over many cycles. A shock is over before the damping "
            "has acted on the first peak.",
            "Damping hardly touches the first swing a shock sets off, whatever the Q: the peak barely moves, 1.65 "
            "to 1.74.",
            "Less damping can't lower the peak; it barely raises it, as the shock is over before damping acts.",
        ),
        setup=dict(q=50.0),
        predict=True,
    )


def _square_top(rng: np.random.Generator) -> Question:
    return Question(
        "A square pulse, a step up and a step down. At the top of its spectrum (stiff oscillators), how high is the "
        "SRS against the pulse's peak?",
        0,
        "Nearly twice it, 1.85 × at Q = 10: a stiff oscillator overshoots a step, to 2 × undamped. A half-sine's top "
        "falls to 1 ×.",
        choices=("Nearly twice it", "About the same", "Far below it"),
        why=(
            "",
            "That's a half-sine's top, whose rise is gradual. A square pulse is a step, and a stiff oscillator "
            "overshoots a step to twice.",
            "A stiff oscillator follows a pulse closely and overshoots a sudden step, to nearly twice; only a soft "
            "one stays below the pulse.",
        ),
        setup=dict(shape=Shape.SQUARE, duration=11.0),
        predict=True,
    )


def _srss_short(rng: np.random.Generator) -> Question:
    return Question(
        "The default chain on a base given a 10 g, 100 ms half-sine, its modes' peaks from the SRS combined by SRSS. "
        "Against the exact peak acceleration at the last mass, the SRSS comes out…",
        0,
        "…short: 6.62 g against 9.14 g exactly, −28 %. A shock sets every mode off at once and they peak nearly "
        "together, early; the SRSS assumes unrelated times. ABS gives 11.0 g, NRL 9.27 g.",
        choices=("Short", "About right", "Over"),
        why=(
            "",
            "SRSS assumes the modes peak at unrelated times. A shock sets them all off at once and they peak "
            "nearly together, early, so it comes out short.",
            "That's ABS, which adds the peaks (11.0 g). SRSS, assuming unrelated times, falls short of a shock's "
            "peaks in step.",
        ),
        setup=dict(**UNIFORM, duration=100.0, tab=TAB_BUILDING),
        predict=True,
    )


def _zero_shift(rng: np.random.Generator) -> Question:
    return Question(
        "A pyrotechnic transient's record gets a 1 % offset, an accelerometer's zero shift. What happens to its "
        "spectrum's low end?",
        0,
        "It rises, about ten times at 0.2 Hz: integrated over the record the offset is a velocity change the shock "
        "didn't have, and the soft oscillators ring with it (the 2π f Δv line).",
        choices=("It rises a lot", "It hardly changes", "It falls"),
        why=(
            "",
            "Integrated over the record the offset is a velocity change the shock didn't have, and the soft "
            "oscillators ring with it.",
            "An offset adds a false velocity change, which can only add response at the low end.",
        ),
    )


def _test_spec(rng: np.random.Generator) -> Question:
    fc = pick(rng, (50, 100, 200, 500))
    A = pick(rng, (20, 50, 100))
    x, top = _half_sine_peak()
    T = round(1000 * x / fc, 2)  # ms, as the box holds it
    reach = float(_peak_srs(Pulse(Shape.HALF_SINE, A, T / 1000), np.array([fc]))[0])
    lowest = rounded(0.95 * reach, 2)
    highest = rounded(1.25 * A, 2)
    dv = AREA[Shape.HALF_SINE] * A * G * T / 1000
    most_dv = rounded(1.1 * dv, 2)

    def goal(t: ShockState):
        assert t.duration is not None, "the page's state has its duration"
        pulse = Pulse(t.shape, t.peak, 1e-3 * t.duration)
        rec = record(pulse, sample_rate(pulse, fc))
        at = float(srs(rec, np.array([fc]), 1 / (2 * t.q)).maximax[0]) / G
        return (
            Requirement("A half-sine", t.shape.value, t.shape is Shape.HALF_SINE),
            kept("Q", t.q, Q),
            at_least(f"The SRS at {number(fc)} Hz", at, lowest, "g"),
            at_most("The peak", t.peak, highest, "g"),
            at_most("The velocity change", rec.velocity_change, most_dv, "m/s"),
        )

    return Question(
        f"A shock test on a half-sine machine must put {number(lowest, 2)} g or more (SRS, Q = 10) into a component at "
        f"{sig(fc, 6)} Hz. The machine gives at most {number(highest, 2)} g and a velocity change of at most "
        f"{number(most_dv, 2)} m/s. Choose the pulse's peak and duration.",
        0,
        f"The spectrum is A times a curve in f T, highest ({number(top)} ×) at f T ≈ {number(x)}: T = "
        f"{number(x)}/{sig(fc, 6)} Hz = {sig(T, 6)} ms. Then A = {sig(A, 6)} g gives {number(reach)} g at {sig(fc, 6)} Hz, with "
        f"Δv = 2AT/π = {number(dv)} m/s. A shorter pulse at the peak limit does too, its Δv lower; a longer one soon "
        "runs out of velocity change.",
        setup=dict(peak=float(A), duration=round(10 * T, 2)),
        goal=goal,
        design=dict(peak=float(A), duration=T),
    )


PROBLEMS = tuple(
    Problem(key, title, "shock_page", f"See {page_link('shock_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("velocity-change", "A pulse's velocity change", "regions", "Three regions", _velocity_change),
        ("soft-asymptote", "A soft oscillator's peak", "regions", "Three regions", _soft_asymptote),
        ("rattle-space", "A soft mount's stretch", "tripartite", "Four-way paper", _rattle_space),
        ("hardest-hit", "Which component it hits hardest", "regions", "Three regions", _hardest_hit),
        ("component-force", "A component's mount force", "srs", "The shock response spectrum", _component_force),
        ("combine", "Modes' peaks combined", "chain", "The chain's peak from the spectrum", _combine),
        ("more-q", "Predict: lighter damping", "damping", "Damping", _more_q),
        ("square-top", "Predict: a square pulse's top", "regions", "Three regions", _square_top),
        ("srss-short", "Predict: SRSS on a shock", "chain", "The chain's peak from the spectrum", _srss_short),
        ("zero-shift", "A zero shift", "measured", "Measured shocks", _zero_shift),
        ("test-spec", "Spec: a shock test's pulse", "regions", "Three regions", _test_spec),
    )
)
