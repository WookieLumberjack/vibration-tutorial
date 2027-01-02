"""Shock and earthquakes' course content (#478 Phase 5): its Things to try, practice problems, tips and notes.

Each trial is a `view_models/shock.ShockState`: a shot fired on the table at once. The pulses' trials leave the
building and the pulse's duration to the page's (the Simulation chain); the earthquakes' stand a five-story
building on it. Every number in a note is the live run's, checked by `tests/test_shock_view.py`.
"""

from __future__ import annotations

import functools
import math
from typing import Any

import numpy as np

from ..core.model import ChainSystem
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, kept, number, pick, rounded
from ..core.random_vibration import G
from ..core.seismic import GROUNDS, Design, Rule, building, combine, correlation, design_sa, modal, with_tank
from ..core.shock import Pulse, Shape, record, sample_rate, srs
from ..view_models.chain_state import elements
from ..view_models.shock import TAB_BUILDING, TAB_DESIGN, TAB_SPECTRUM, ShockState, design
from ..view_models.text import number as sig
from . import shock_figures
from .links import load_notes, page_link
from .trials_text import trials_html

Q = 10.0  # the row's, by custom
_FIVE = elements(building(5))  # the earthquakes' building: five 10 t floors on 5 MN/m stories, ζ₁ 5 %
FIVE_M, FIVE_K, FIVE_C = _FIVE["masses"], _FIVE["springs"], _FIVE["dampers"]

TRIALS = (
    ShockState(
        "Half-sine",
        "A 10 g, 100 ms half-sine fired on the table under twelve oscillators from 1 to 100 Hz, at <m>Q</m> = 10. <then>The "
        "stiff ones follow the table (10.1 g at 100 Hz); the one near <m>fτ</m> = 0.8 takes the most, 16.5 g at 8.1 Hz, "
        "1.65 × the table's peak; the soft ones take the pulse as a blow, <m>Δv</m> = 6.24 m/s, and swing after it "
        "(3.69 g at 1 Hz, residual).",
    ),
    ShockState(
        "Terminal-peak sawtooth",
        "Rising slowly, dropping at once. <then>The drop sets the stiffer oscillators ringing, so the top of the spectrum "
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
        "3.18, 4.88 and 5.98 Hz). <then>The 1 Hz oscillator, near mode 1, takes 22.3 g from the 10 g shot, six times what it "
        "took on the table; the stiff ones follow the floor, 9.1 g. A component is specified by the spectrum where it's "
        "mounted, not at the base.",
        mount=4,
        picked=0,
    ),
    ShockState(
        "Modes combined",
        "The building is a row of oscillators too: each mode one at its own <m>f</m> and <m>ζ</m>, driven by "
        "<m>Γ</m> times the table. Mode 1 carries 89 % of the mass. From the spectrum the base shear is 197 N by ABS, "
        "186 by NRL, 154 by SRSS (CQC the same, the modes far apart); the run's is 135 N. Base shear is nearly all "
        "mode 1, and the other modes' smaller peaks come at other moments, so even the root of the squares is over "
        "here.",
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
        "matched to the code's spectrum at 0.3 g. On ground C its base shear in the run is 223 kN (230 by CQC from the "
        "spectrum). On ground D the plateau runs on to <m>T<sub>C</sub></m> = 0.8 s, near the building's period, and "
        "<m>S</m> rises to 1.35: 355 kN in the run, 357 from the spectrum.",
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
        "The first story a fifth as stiff, 1 MN/m (an open ground floor): <then><m>T<sub>1</sub></m> = 1.58 s, further down "
        "the spectrum, so the base shear falls to 101 kN. But the first story drifts 101 mm against 45 mm, 67 % of the "
        "roof's 151 mm: the building's sway in one story, which is where it yields and fails.",
        tab=TAB_BUILDING,
        quake=True,
        speed=1.0,
        masses=FIVE_M,
        springs=(1e6,) + FIVE_K[1:],
        dampers=FIVE_C,
    ),
    ShockState(
        "Base isolation",
        "The five stories on a 10 t slab on bearings of 300 kN/m at 15 % damping: <then>the whole building's period 2.94 s, "
        "past the spectrum's plateau. The story above the bearings carries 56 kN against 223 kN fixed to the ground, "
        "and drifts 11 mm against 45 mm; the bearings move 184 mm.",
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
    "duration": "<p>The pulse's duration τ. The spectrum's shape depends on fτ: the row spans fτ from 0.1 to 10.</p>",
    "q": "<p>The oscillators' Q = 1/2ζ, the same for every one. Shock specifications use Q = 10 (ζ = 5 %).</p>",
    "pga": "<p>The earthquake's peak ground acceleration a<sub>g</sub> on rock, in g.</p>",
    "ground": "<p>The ground type: it sets the design spectrum's amplification S and its corners.</p>",
    "zeta_design": "<p>The damping the design spectrum is drawn for: the building's as designed (dampers added). "
    "η = √(10/(5 + ζ%)) scales the code's 5 % spectrum, down to 0.55.</p>",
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
    trials=trials_html(TRIALS),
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
    area = {Shape.HALF_SINE: "2Aτ/π", Shape.SQUARE: "Aτ"}.get(shape, "Aτ/2")
    return Question(
        f"A {shape.value.lower()} pulse, {sig(A, 6)} g for {sig(T, 6)} ms. What velocity change does it give the base?",
        dv,
        f"Δv is the pulse's area, {area}: A = {sig(A, 6)} × 9.807 = {number(A * G)} m/s², τ = {sig(T / 1000, 6)} s, so Δv = "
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
        f"fτ = {number(f * T / 1000)} ≪ 1: it takes the pulse as an impulse, Δv = 2Aτ/π = {number(dv)} m/s, and "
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
        f"The mount stays put while the base moves off at Δv = 2Aτ/π = {number(dv)} m/s, then rings at that speed: "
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
        f"A half-sine's spectrum peaks at fτ ≈ {number(x)}, an oscillator whose period is a little longer than the "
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
        "A half-sine's spectrum at Q = 10 peaks at 1.65 × the pulse's peak. What does it peak at with twice the "
        "damping, Q = 5?",
        0,
        "A little less, 1.56 ×: the shock is over before the damping has acted much on the primary peak, either "
        "way. A steady sine's resonance would halve.",
        choices=("A little less", "About half as much", "About 1/√2 as much", "More"),
        why=(
            "",
            "That's a steady sine's resonance, Q itself, which builds over many cycles. A shock is over before the "
            "damping has acted much on the first peak.",
            "Damping hardly touches the first swing a shock sets off, whatever the Q: the peak moves only 1.65 to "
            "1.56.",
            "More damping can't raise the peak; it lowers it a little, as the shock is over before damping acts.",
        ),
        setup=dict(q=5.0),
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
        "…short: 6.62 g against 9.14 g exactly, −28 %. At the last mass modes 1 and 2 count about alike, and the "
        "shock sets them off together, so their peaks add nearly in step; the SRSS assumes unrelated times. (The base "
        "shear, nearly all mode 1, comes out the other way: which modes rule a response, and whether they peak "
        "together there, decides.) ABS gives 11.0 g, NRL 9.27 g.",
        choices=("Short", "About right", "Over"),
        why=(
            "",
            "SRSS assumes the modes peak at unrelated times. At the last mass modes 1 and 2 count about alike, "
            "and the shock sets them off together, so they peak nearly in step and it comes out short.",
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
        f"The spectrum is A times a curve in fτ, highest ({number(top)} ×) at fτ ≈ {number(x)}: τ = "
        f"{number(x)}/{sig(fc, 6)} Hz = {sig(T, 6)} ms. Then A = {sig(A, 6)} g gives {number(reach)} g at {sig(fc, 6)} Hz, with "
        f"Δv = 2Aτ/π = {number(dv)} m/s. A shorter pulse at the peak limit does too, its Δv lower; a longer one soon "
        "runs out of velocity change.",
        setup=dict(peak=float(A), duration=round(10 * T, 2)),
        goal=goal,
        design=dict(peak=float(A), duration=T),
    )


SHOCK_PROBLEMS = tuple(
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


# ------------------------------------------------------------------ earthquakes' problems (from the retired Seismic page)
def _quake(n: int = 5, m: float = 1e4, k: float = 5e6, **changes: Any) -> dict[str, Any]:
    """A setup: an earthquake under a uniform shear building of n stories, on the Design tab."""
    return {"quake": True, "tab": TAB_DESIGN, **elements(building(n, m, k)), **changes}


def _system(t: ShockState) -> ChainSystem:
    system = t.chain()
    assert system is not None, "a practice state has its building"
    return system


def _base_shear(t: ShockState, rule: Rule = Rule.CQC) -> float:
    d = design(t)
    m = modal(_system(t), d)
    return float(combine(m.shear, rule, correlation(m.f, d.zeta))[0])


def _sa(rng: np.random.Generator) -> Question:
    ground = int(pick(rng, range(len(GROUNDS))))
    pga, T = pick(rng, (0.1, 0.2, 0.3, 0.4)), pick(rng, (0.1, 0.3, 0.6, 1.0, 1.5, 2.5))
    d = Design(pga, GROUNDS[ground], 0.05)
    S, TB, TC, TD = d.corners
    sa = float(design_sa(d, np.array([T]))[0]) / G
    if T < TB:
        branch = "below T<sub>B</sub>: a<sub>g</sub>S[1 + T/T<sub>B</sub>(2.5η − 1)]"
    elif T <= TC:
        branch = "on the plateau: 2.5η a<sub>g</sub>S"
    elif T <= TD:
        branch = "between T<sub>C</sub> and T<sub>D</sub>: 2.5η a<sub>g</sub>S T<sub>C</sub>/T"
    else:
        branch = "past T<sub>D</sub>: 2.5η a<sub>g</sub>S T<sub>C</sub>T<sub>D</sub>/T²"
    return Question(
        f"A design spectrum for a<sub>g</sub> = {sig(pga, 6)} g on ground type {GROUNDS[ground]}: S = {sig(S, 6)}, "
        f"T<sub>B</sub> = {sig(TB, 6)} s, T<sub>C</sub> = {sig(TC, 6)} s, T<sub>D</sub> = {sig(TD, 6)} s, ζ = 5 % (η = 1). What is "
        f"S<sub>a</sub> at T = {sig(T, 6)} s?",
        sa,
        f"{sig(T, 6)} s is {branch} = {number(sa)} g.",
        unit="g",
        setup=_quake(pga=pga, ground=ground),
    )


def _eta(rng: np.random.Generator) -> Question:
    zeta = pick(rng, (2, 3, 8, 10, 15, 20))
    eta = Design(zeta=zeta / 100).eta
    return Question(
        f"Dampers bring every mode of a building to ζ = {sig(zeta, 6)} %. By what factor η does that scale its design "
        "spectrum, against 5 %?",
        eta,
        f"η = √(10/(5 + ζ%)) = √(10/{sig(5 + zeta, 6)}) = {number(eta)}"
        + (": the spectrum rises." if eta > 1 else f": every peak {number(100 * (1 - eta))} % lower."),
        setup=_quake(zeta_design=float(zeta)),
    )


def _period(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (3, 4, 5, 6, 8)))
    m, k = pick(rng, (5, 10, 20)), pick(rng, (2, 5, 10, 20))
    T = float(modal(building(n, 1000 * m, 1e6 * k), Design()).T[0])
    w = 2 * math.sqrt(k * 1e6 / (m * 1000)) * math.sin(math.pi / (2 * (2 * n + 1)))
    return Question(
        f"A uniform shear building of {n} stories: {sig(m, 6)} t floors on {sig(k, 6)} MN/m stories. What is its first mode's "
        "period?",
        T,
        f"A uniform chain fixed at the ground and free at the top has ω<sub>r</sub> = 2√(k/m) sin((2r − 1)π/(2(2n + "
        f"1))): ω₁ = 2 × √({number(k * 1e6 / (m * 1000))}) × sin(π/{2 * (2 * n + 1)}) = {number(w)} rad/s, so T₁ = "
        f"2π/ω₁ = {number(T)} s.",
        unit="s",
        setup=_quake(n, 1000 * m, 1e6 * k),
    )


def _effective_mass(rng: np.random.Generator) -> Question:
    m1, m2 = pick(rng, (10, 15, 20)), pick(rng, (5, 10, 15))
    a = pick(rng, (1.3, 1.5, 1.8, 2.0))
    num, den = m1 + m2 * a, m1 + m2 * a * a
    meff = num * num / den
    return Question(
        f"A two-story building, {sig(m1, 6)} t on the first floor and {sig(m2, 6)} t on the second, has a mode shaped (1, {sig(a, 6)}). "
        "What is that mode's effective mass?",
        meff,
        f"M<sub>eff</sub> = (φᵀM1)²/φᵀMφ = ({sig(m1, 6)} + {sig(m2, 6)} × {sig(a, 6)})²/({sig(m1, 6)} + {sig(m2, 6)} × {sig(a, 6)}²) = "
        f"{number(num)}²/{number(den)} = {number(meff)} t, {number(100 * meff / (m1 + m2))} % of the "
        f"{sig(m1 + m2, 6)} t.",
        unit="t",
    )


def _modal_shear(rng: np.random.Generator) -> Question:
    meff, sa = pick(rng, (30, 44, 60, 85, 120)), pick(rng, (0.2, 0.35, 0.5, 0.8))
    V = meff * sa * G
    return Question(
        f"A mode with {sig(meff, 6)} t of effective mass sits at S<sub>a</sub> = {sig(sa, 6)} g on the design spectrum. What base "
        "shear does it give?",
        V,
        f"V = M<sub>eff</sub>S<sub>a</sub> = {sig(meff, 6)} t × {sig(sa, 6)} × 9.81 m/s² = {number(V)} kN.",
        unit="kN",
    )


def _srss(rng: np.random.Generator) -> Question:
    v = (pick(rng, (150, 200, 250)), pick(rng, (40, 60, 80)), pick(rng, (10, 20, 30)))
    srss = math.sqrt(sum(x * x for x in v))
    return Question(
        f"Three well-separated modes give base shears of {sig(v[0], 6)}, {sig(v[1], 6)} and {sig(v[2], 6)} kN. What base shear does "
        "SRSS combine them into?",
        srss,
        f"√({sig(v[0], 6)}² + {sig(v[1], 6)}² + {sig(v[2], 6)}²) = {number(srss)} kN (ABS would say {sig(sum(v), 6)} kN; CQC, with the modes "
        "this far apart, about the same as SRSS).",
        unit="kN",
    )


def _rho(rng: np.random.Generator) -> Question:
    ratio, zeta = pick(rng, (1.05, 1.1, 1.2, 1.5, 3.0)), pick(rng, (0.02, 0.05, 0.1))
    rho = float(correlation(np.array([1.0, ratio]), zeta)[0, 1])
    return Question(
        f"Two modes, ζ = {sig(100 * zeta, 6)} % each, their frequencies {sig(ratio, 6)} times apart. What is Der Kiureghian's "
        "correlation ρ between them?",
        rho,
        f"ρ = 8ζ²(1 + r)r<sup>3/2</sup> / ((1 − r²)² + 4ζ²r(1 + r)²) with r = {sig(ratio, 6)}: {number(rho)}"
        + (": well apart, SRSS will do." if rho < 0.1 else ": correlated, so CQC's cross term matters."),
        tolerance=0.02,
    )


def _soft_soil(rng: np.random.Generator) -> Question:
    return Question(
        "A five-story building four times as stiff as the trial's (T₁ = 0.49 s) is moved from ground type C to D, "
        "the same a<sub>g</sub>. What does its base shear do?",
        0,
        "It rises a little, 374 to 439 kN, as S does (1.15 to 1.35): T₁ = 0.49 s is on the plateau on both grounds "
        "(it ends at T<sub>C</sub> = 0.6 s on C, 0.8 s on D), so only the soil factor changes. It's a building past "
        "T<sub>C</sub> that the plateau's longer reach catches.",
        choices=("It rises a little, as S does", "It rises by more than half", "It stays the same", "It falls"),
        why=(
            "",
            "That needs mode 1 past the plateau, where D's longer one reaches it. At 0.49 s this one is on the "
            "plateau on both grounds, so only S changes.",
            "Softer ground amplifies the shaking: S rises from 1.15 to 1.35, and the whole spectrum with it.",
            "Softer ground amplifies the shaking (S from 1.15 to 1.35): the shear rises.",
        ),
        setup=_quake(k=2e7, ground=3),
        predict=True,
    )


def _stiffer(rng: np.random.Generator) -> Question:
    return Question(
        "Every story of the five-story building (T₁ = 0.99 s, past T<sub>C</sub> = 0.6 s on ground C) is made twice "
        "as stiff. What does its base shear do?",
        0,
        "It rises, 229 to 322 kN: T₁ falls by √2 to 0.70 s, still on the 1/T branch, so S<sub>a</sub> rises by √2. A "
        "stiffer building attracts more force (its drifts still fall).",
        choices=("It rises", "It falls", "It stays the same"),
        why=(
            "",
            "The drifts fall, but the force rises: T₁ moves left on the 1/T branch, where S<sub>a</sub> grows as 1/T.",
            "On the 1/T branch S<sub>a</sub> grows as the period falls: twice the stiffness is 1/√2 of T₁ and √2 "
            "of the force.",
        ),
        setup=_quake(k=1e7),
        predict=True,
    )


def _tank_srss(rng: np.random.Generator) -> Question:
    return Question(
        "A tank on the roof, tuned to mode 1, splits it into two close modes (0.96 and 1.06 Hz). Against CQC, what "
        "does SRSS give for the base shear?",
        0,
        "Less, 165 kN against CQC's 200, which is near the records' mean: SRSS treats the two modes as independent, but with ρ = "
        "0.50 they move together much of the time, and CQC keeps the cross term.",
        choices=("Less", "About the same", "More"),
        why=(
            "",
            "Two close modes (ρ = 0.50) move together much of the time; SRSS drops their cross term, which CQC keeps.",
            "SRSS leaves out the positive cross term of two close modes in step, so it comes out under CQC, not over.",
        ),
        setup=dict(quake=True, tab=TAB_BUILDING, rule=Rule.SRSS, **elements(with_tank(building(5), 0.01))),
        predict=True,
    )


def _abs(rng: np.random.Generator) -> Question:
    return Question(
        "Combining the five-story building's modes by ABS (adding their peaks), against the mean of the records. "
        "What does ABS give?",
        0,
        "Too much, 277 kN against the records' 235: ABS assumes every mode peaks at the same moment, and modes this "
        "far apart (ρ₁₂ = 0.007) don't.",
        choices=("Too much", "About the records' mean", "Too little"),
        why=(
            "",
            "ABS assumes every mode peaks at the same moment; modes this far apart (ρ₁₂ = 0.007) don't, so it "
            "overestimates.",
            "Adding every mode's peak is the most they could give together, never less than what they do.",
        ),
        setup=_quake(rule=Rule.ABS, tab=TAB_BUILDING),
        predict=True,
    )


def _damping_spec(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (4, 5, 6)))
    ground = int(pick(rng, (1, 2, 3)))
    pga = pick(rng, (0.2, 0.3, 0.4))
    zd = pick(rng, (10, 12, 15, 20))  # %, the design
    start = ShockState("", "", **_quake(n, pga=pga, ground=ground))
    designed = ShockState("", "", **_quake(n, pga=pga, ground=ground, zeta_design=float(zd)))
    limit = rounded(1.04 * _base_shear(designed) / 1000)  # kN
    most = float(round(1.3 * zd))
    given = _system(start)

    def goal(t: ShockState):
        system = _system(t)
        same = (
            system.n == given.n
            and np.allclose(system.masses, given.masses)
            and np.allclose(system.stiffness, given.stiffness)
        )
        return (
            Requirement(f"The {n}-story building as given", f"{system.n} floors", bool(same)),
            kept("a<sub>g</sub>", t.pga, pga, "g"),
            Requirement("Ground type", GROUNDS[t.ground], t.ground == ground),
            at_most("Damping ζ", t.zeta_design, most, "%"),
            at_most("Base shear", _base_shear(t) / 1000, limit, "kN"),
        )

    lo, hi = 5.0, float(zd)
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        trial = ShockState("", "", **_quake(n, pga=pga, ground=ground, zeta_design=mid))
        lo, hi = (mid, hi) if _base_shear(trial) / 1000 > limit else (lo, mid)
    return Question(
        f"The uniform {n}-story building (10 t floors, 5 MN/m stories) on ground type {GROUNDS[ground]}, "
        f"a<sub>g</sub> = {sig(pga, 6)} g. Dampers can raise every mode's ζ, to {sig(most, 6)} % at most. Choose ζ so that the "
        f"base shear, combined by CQC, is {number(limit)} kN or less.",
        0,
        f"Every peak scales with η = √(10/(5 + ζ%)), down to 0.55: at 5 % the base shear is "
        f"{number(_base_shear(start) / 1000)} kN, so η must come down to {number(limit * 1000 / _base_shear(start))}, "
        f"ζ ≥ about {number(hi)} % (ζ = {sig(zd, 6)} % gives {number(_base_shear(designed) / 1000)} kN).",
        setup=_quake(n, pga=pga, ground=ground),
        goal=goal,
        design=_quake(n, pga=pga, ground=ground, zeta_design=float(zd)),
    )


def _isolated(t: ShockState) -> tuple[float, float]:
    """The shear in the story above the bearings and the bearings' own displacement, by CQC (N, m)."""
    d = design(t)
    m = modal(_system(t), d)
    rho = correlation(m.f, d.zeta)
    return float(combine(m.shear, Rule.CQC, rho)[1]), float(combine(m.displacement, Rule.CQC, rho)[0])


def _isolation_spec(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (4, 5, 6)))
    ground = int(pick(rng, (1, 2)))
    pga = pick(rng, (0.2, 0.3, 0.4))
    period = pick(rng, (2.0, 2.5, 3.0))  # s, the design's
    masses = (1e4,) * (n + 1)  # the floors on a slab of the same mass
    kb = rounded(sum(masses) * (2 * math.pi / period) ** 2)
    dampers = (0.0,) * (n + 1)
    common: dict[str, Any] = dict(
        quake=True, pga=pga, ground=ground, zeta_design=15.0, tab=TAB_BUILDING, masses=masses, dampers=dampers
    )
    start = dict(common, springs=(5e6,) * (n + 1))  # the slab fixed to the ground as a story
    design = dict(common, springs=(kb,) + (5e6,) * n)
    shear, drift = _isolated(ShockState("", "", **design))
    shear_limit = rounded(1.15 * shear / 1000)  # kN
    move_limit = rounded(1.05 * drift * 1000)  # mm

    def goal(t: ShockState):
        system = _system(t)
        same = system.n == n + 1 and np.allclose(system.masses, masses) and np.allclose(system.stiffness[1:], 5e6)
        above, move = _isolated(t)
        return (
            Requirement(f"The {n} stories on their slab as given", f"{system.n} masses", bool(same)),
            kept("a<sub>g</sub>", t.pga, pga, "g"),
            Requirement("Ground type", GROUNDS[t.ground], t.ground == ground),
            kept("Damping ζ", t.zeta_design, 15.0, "%"),
            at_most("Shear above the bearings", above / 1000, shear_limit, "kN"),
            at_most("The bearings' displacement", move * 1000, move_limit, "mm"),
        )

    return Question(
        f"The uniform {n}-story building (10 t floors, 5 MN/m stories) stands on a 10 t slab, on ground type "
        f"{GROUNDS[ground]}, a<sub>g</sub> = {sig(pga, 6)} g, ζ = 15 %. Choose the bearings under the slab (story 1's "
        f"k<sub>1</sub>) so that the story above them carries {number(shear_limit)} kN or less, by CQC, while the "
        f"bearings move {number(move_limit)} mm or less.",
        0,
        f"The whole {number(sum(masses) / 1000)} t moves on the bearings at T<sub>b</sub> = 2π√(Σm/k<sub>1</sub>). "
        f"A longer period lowers the shear (S<sub>a</sub> falls), but the bearings move more, up to the spectrum's "
        f"T<sub>D</sub>: a period of about {sig(period, 6)} s, k<sub>1</sub> ≈ {number(kb)} N/m, meets both.",
        setup=start,
        goal=goal,
        design=design,
    )


SEISMIC_PROBLEMS = tuple(
    Problem(key, title, "shock_page", f"See {page_link('shock_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("design-sa", "Reading the design spectrum", "design-spectrum", "A design spectrum", _sa),
        ("eta", "Damping's correction", "design-spectrum", "A design spectrum", _eta),
        ("period", "A building's period", "participation", "Participation and effective mass", _period),
        ("effective-mass", "Effective mass", "participation", "Participation and effective mass", _effective_mass),
        ("modal-shear", "A mode's base shear", "participation", "Participation and effective mass", _modal_shear),
        ("srss", "SRSS", "combination", "Combining the modes", _srss),
        ("rho", "Two modes' correlation", "combination", "Combining the modes", _rho),
        ("soft-soil", "Predict: softer soil", "design-spectrum", "A design spectrum", _soft_soil),
        ("stiffer", "Predict: a stiffer building", "design-spectrum", "A design spectrum", _stiffer),
        ("tank-srss", "Predict: close modes by SRSS", "combination", "Combining the modes", _tank_srss),
        ("abs", "Predict: ABS", "combination", "Combining the modes", _abs),
        ("damping-spec", "Spec: damping for a base shear", "design-spectrum", "A design spectrum", _damping_spec),
        ("isolation-spec", "Spec: isolate the base", "isolation", "Base isolation", _isolation_spec),
    )
)

PROBLEMS = SHOCK_PROBLEMS + SEISMIC_PROBLEMS
