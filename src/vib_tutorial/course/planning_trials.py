"""Test planning's course content (#478 Phase 5): its Things to try, practice problems, tips and notes.

The trials and problems are `view_models/planning.PlanningState`s on the trials' chain (eight 1 kg masses on
1000 N/m springs with 1 N·s/m dampers), except the opening, which leaves the chain to the page. A trial sets the
chain running under its operating force; its note's numbers are the steady ODS's, which the live one settles onto.

Working on it: `tests/test_planning_view.py` checks the trials' notes, `tests/test_practice.py` the problems,
`tests/numbers/test_numbers_test_planning.py` the notes' numbers.
"""

from __future__ import annotations

import numpy as np

from ..core.modal import mac
from ..core.model import ChainSystem
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, at_most, number, pick
from ..core.test_planning import Method, ods, quality, shares
from ..view_models.chain_state import elements
from ..view_models.planning import TAB_ODS, TAB_PLACEMENT, PlanningState
from ..view_models.text import number as sig
from . import planning_figures
from .links import load_notes, page_link
from .trials_text import trials_html

EIGHT = ChainSystem(np.ones(8), np.full(8, 1000.0), np.ones(8))
EIGHT_FIELDS = elements(EIGHT)


def _trial(name: str, note: str, **fields) -> PlanningState:
    fields.setdefault("force", 7)
    fields.setdefault("reference", 7)
    return PlanningState(name, note, **fields).with_system(EIGHT)


TRIALS = (
    _trial(
        "Three sensors by effective independence",
        "Eight 1 kg masses on 1000 N/m springs, its first three modes (0.929, 2.755 and 4.487 Hz) the targets, "
        "and three sensors. <then>EfI starts from all eight and drops, in turn, masses 1, 6, 4, 7 and 3, each the one "
        "that adds least to <m>det(ΦᵀΦ)</m>, leaving masses 2, 5 and 8: 10.5 % of all eight's Fisher information. "
        "The modes' noise is 1.61, 1.55 and 1.29 times what eight sensors would give, and no two of them look "
        "alike at the sensors (the auto-MAC's largest off-diagonal is 0.041).",
        hz=0.929,
    ),
    _trial(
        "Three sensors spread evenly",
        "The same chain and targets with three sensors spread evenly, at masses 3, 5 and 8: <then>7.75 % of the Fisher "
        "information, and modes 2 and 3 alike enough at the sensors that their MAC is 0.188. Effective "
        "independence's 2, 5 and 8 differ by one sensor, moved one mass.",
        method=Method.EVEN,
        tab=TAB_PLACEMENT,
        hz=0.929,
        predict=Prediction(
            "Three sensors spread evenly, at masses 3, 5 and 8, instead of effective independence's 2, 5 and 8. "
            "How does their Fisher information compare with EfI's 10.5 % of all eight's?",
            (
                "More: even spacing sees every mode",
                "Less: about three quarters of it",
                "The same: one sensor moved changes little",
            ),
            1,
            why=(
                "Even spacing isn't chosen for these modes: at masses 3, 5 and 8, modes 2 and 3 look alike (MAC "
                "0.188), and the information falls to 7.75 %.",
                "",
                "One sensor moved one mass changes a good deal: 7.75 % against 10.5 %, and modes 2 and 3 are "
                "harder to tell apart.",
            ),
        ),
    ),
    _trial(
        "Sensors bunched at the ground",
        "Three sensors on masses 1, 2 and 3, where every mode starts out the same way, as a sine's first quarter. "
        "Modes 1 and 2 look nearly alike there (MAC 0.976): the fit can hardly tell them apart, the Fisher "
        "information is 7.8 × 10⁻⁷ of eight sensors', and mode 1's noise is 240 times as large. That's spatial "
        "aliasing.",
        method=Method.HAND,
        hand=(0, 1, 2),
        tab=TAB_PLACEMENT,
        hz=0.929,
        predict=Prediction(
            "Three sensors for the chain's first three modes, put on the three masses nearest the ground. What goes "
            "wrong?",
            (
                "Only the highest mode is lost",
                "The sensors overload",
                "Nothing: three sensors do for three modes",
                "The modes look alike at the sensors, and the fit can't tell them apart",
            ),
            3,
            why=(
                "All three are measured, but near the ground every mode starts as a sine's first quarter: modes 1 and 2 look alike, MAC 0.976.",
                'Near the ground the motion is smallest, if anything. The trouble is that the shapes look alike there.',
                "Three can do, but only placed where the modes differ. Near the ground they all start alike, and the fit can't tell them apart.",
                '',
            ),
        ),
    ),
    _trial(
        "One sensor more",
        "Effective independence with four sensors for the three targets <then>keeps masses 2, 3, 5 and 8: the Fisher "
        "information nearly doubles, to 19.9 %, and mode 2's noise falls from 1.55 to 1.23 times eight "
        "sensors'. A spare sensor is cheap insurance against one that fails.",
        sensors=4,
        hz=0.929,
    ),
    _trial(
        "An ODS at mode 2's frequency",
        "The chain driven at mode 2's frequency, 2.755 Hz, by a force on mass 8. With 1 N·s/m dampers the mode "
        "is lightly damped, and it is nearly the whole response: its share is 49.5 times the next largest, and "
        "the ODS's MAC with it is 0.999. That's why ODSs are measured at the peaks.",
        hz=2.755,
        tab=TAB_ODS,
        predict=Prediction(
            "The lightly damped chain driven at exactly its second natural frequency. What does its operational "
            "deflection shape look like?",
            (
                "An even mix of every mode",
                "The static deflection under the force",
                "Mode 1's, the largest",
                "Mode 2's shape",
            ),
            3,
            why=(
                "At a lightly damped mode's frequency that mode is amplified far beyond the rest: 49.5 times the next.",
                "That's the response at 0 Hz. At resonance mode 2 is amplified by its 1/2ζ and swamps the rest.",
                'Mode 1 is largest near its own frequency. At 2.755 Hz mode 2 is on resonance and swamps it.',
                '',
            ),
        ),
    ),
    _trial(
        "Between two modes: a mix",
        "Halfway between modes 1 and 2, at 1.842 Hz, <then>the ODS is neither: its MAC is 0.734 with mode 1 and 0.249 "
        "with mode 2 (the ODS tab's bars: mode 1's share is 0.86 of the ODS's largest, mode 2's 0.50, in "
        "opposite phase). An ODS is what the structure does, not one of its modes.",
        hz=1.842,
        tab=TAB_ODS,
    ),
    _trial(
        "Move the force",
        "The same 1.842 Hz, the force now on mass 4: <then>the ODS changes (MAC 0.650 with mode 1, 0.331 with mode 2), "
        "and masses 1 to 4 hardly move, the rest swinging the other way. The modes don't depend on where the "
        "force is; an ODS does.",
        force=3,
        hz=1.842,
        tab=TAB_ODS,
    ),
    _trial(
        "A reference that hardly moves",
        "The same ODS measured against a reference sensor on mass 1, which moves only 3.2 % as much as mass 8. "
        "<then>Every ratio <m>X<sub>j</sub>/X<sub>ref</sub></m> is then up to 32 times larger, and in a real test the "
        "reference's noise is magnified by as much. Put the reference where the ODS moves most (mass 8 here).",
        force=3,
        hz=1.842,
        reference=0,
        tab=TAB_ODS,
    ),
)


# The opening: the chain the page follows, at rest, driven at mode 1 on its last mass.
OPENING = PlanningState("", "")


# ------------------------------------------------------------------ practice problems
def _one_mode_share(rng: np.random.Generator) -> Question:
    shape = tuple(float(pick(rng, (0.2, 0.4, 0.5, 0.7, 0.8, 1.0))) for _ in range(3))
    i = int(rng.integers(3))
    e = float(shares(np.array(shape)[:, None])[i])
    return Question(
        f"A test targets one mode, whose shape at three candidate sensors is ({sig(shape[0], 6)}, {sig(shape[1], 6)}, "
        f"{sig(shape[2], 6)}). What is sensor {i + 1}'s effective independence E<sub>{i + 1}</sub>?",
        e,
        f"With one target, E<sub>j</sub> = φ<sub>j</sub>² / Σ φ<sub>k</sub>²: {sig(shape[i], 6)}² / "
        f"{number(sum(x * x for x in shape))} = {number(e)}. The shares add up to 1, the number of targets.",
    )


def _bunched(rng: np.random.Generator) -> Question:
    return Question(
        "Three sensors for a chain's first three modes are put on the three masses at its free end, m6 to m8. What "
        "goes wrong?",
        0,
        "At the free end too the modes look alike, if less than near the ground (the auto-MAC's largest off-diagonal "
        "0.82): three neighbors see too little of each shape to tell them apart, and the noise in the estimates grows "
        "(44 times for mode 2 on the eight-mass chain). Spreading the sensors out is what keeps the shapes apart.",
        choices=(
            "The modes look alike at the sensors: the fit can't tell them apart",
            "Nothing: three sensors are enough for three modes",
            "The sensors overload",
            "Only the highest mode is lost",
        ),
        why=(
            "",
            "Three sensors can do it, but not bunched: three neighbors see too little of each shape, and there the "
            "modes look alike (0.82).",
            "The free end moves most, but a sensor's range isn't the trouble: the modes look alike at three "
            "neighboring masses.",
            "All three suffer: at those sensors the modes look alike, and the noise in every estimate grows (25, 44 "
            "and 20 times).",
        ),
        setup=dict(method=Method.HAND, hand=(5, 6, 7), tab=TAB_PLACEMENT, **EIGHT_FIELDS),
        predict=True,
    )


def _ods_at_mode(rng: np.random.Generator) -> Question:
    return Question(
        "A lightly damped chain is driven at exactly its third natural frequency. What does its operational "
        "deflection shape look like?",
        0,
        "Mode 3's shape: at its own frequency a lightly damped mode's response is 1/(2ζ) times its static share, "
        "so it outweighs every other mode by far (MAC over 0.99 on the eight-mass chain), though mode 1 is much the "
        "largest statically. Between modes, or with heavy damping, the ODS is a mix.",
        choices=(
            "Mode 3's shape",
            "Mode 1's shape, the largest",
            "The static deflection under the force",
            "An even mix of all the modes",
        ),
        why=(
            "",
            "Mode 1 is the largest statically, but at mode 3's frequency mode 3's response is 1/(2ζ) times its "
            "static share: it outweighs the rest.",
            "That's the ODS near 0 Hz. At a natural frequency a lightly damped mode is amplified 1/(2ζ) times, and "
            "dominates.",
            "A mix is what a frequency between modes, or heavy damping, gives; at a light mode's own frequency it "
            "dominates.",
        ),
        setup=dict(hz=4.487, tab=TAB_ODS, **EIGHT_FIELDS),
        predict=True,
    )


def _reference(rng: np.random.Generator) -> Question:
    force = int(pick(rng, (3, 4, 7)))
    hz = float(pick(rng, (1.2, 1.842, 3.6)))
    system = EIGHT
    x = ods(system, force, hz)
    best = int(np.argmax(np.abs(x)))
    return Question(
        f"The eight-mass chain (1 kg, 1000 N/m, 1 N·s/m) runs at {sig(hz, 6)} Hz with a force on mass {force + 1}. On "
        "which mass should the ODS's reference sensor go?",
        best + 1,
        f"Where the ODS moves most, mass {best + 1}: every other sensor is divided by the reference, so a "
        "reference that hardly moves magnifies its own noise into every ratio. (The page's center plot shows the "
        "ODS: pick its largest entry.)",
        setup=dict(force=force, hz=hz, tab=TAB_ODS, **EIGHT_FIELDS),
    )


def _hand_spec(rng: np.random.Generator) -> Question:
    targets = 3
    floor = float(pick(rng, (8.0, 10.0)))

    def goal(t: PlanningState):
        system = t.system()
        _, phi = system.modes()
        sensors = np.array(sorted(set(t.hand)), dtype=int) if t.method is Method.HAND else np.zeros(0, dtype=int)
        q = quality(phi[:, :targets], sensors) if sensors.size else None
        return (
            Requirement("Placed by hand", "yes" if t.method is Method.HAND else "no", t.method is Method.HAND),
            Requirement("The eight-mass chain kept", "kept" if system.n == 8 else "changed", system.n == 8),
            at_most("Sensors", float(sensors.size), 3.0),
            at_least("Fisher information", 100 * q.information if q else 0.0, floor, "%"),
            at_most("Auto-MAC's largest off-diagonal", q.worst if q else 1.0, 0.1),
        )

    return Question(
        f"Place three sensors by hand on the eight-mass chain for its first {targets} modes, with at least {sig(floor, 6)} "
        "% of all eight's Fisher information and no auto-MAC off-diagonal above 0.1.",
        0,
        "Spread them, with one at the free end, where every mode moves: masses 2, 5 and 8 (effective "
        "independence's pick) give 10.5 % and 0.041. Evenly spaced 3, 5 and 8 fall short: 7.75 % and 0.188.",
        setup=dict(method=Method.HAND, hand=(0, 1, 2), tab=TAB_PLACEMENT, **EIGHT_FIELDS),
        goal=goal,
        design=dict(method=Method.HAND, hand=(1, 4, 7), tab=TAB_PLACEMENT, **EIGHT_FIELDS),
    )


def _par(x: float) -> str:
    """A number as a factor in a printed sum: in brackets when it's negative, so (−1)² isn't read as −1²."""
    return f"({sig(x, 6)})" if x < 0 else f"{sig(x, 6)}"


def _two_mode_share(rng: np.random.Generator) -> Question:
    while True:
        rows = [tuple(float(pick(rng, (-1, -0.5, 0.5, 1, 2))) for _ in range(2)) for _ in range(3)]
        phi = np.array(rows)
        G = phi.T @ phi
        if abs(np.linalg.det(G)) > 0.5:
            break
    i = int(rng.integers(3))
    e = float(shares(phi)[i])
    a, b, c = (float(G[0, 0]), float(G[0, 1]), float(G[1, 1]))
    det = a * c - b * b
    p, q = rows[i]
    shown = ", ".join(f"({sig(x, 6)}, {sig(y, 6)})" for x, y in rows)
    return Question(
        f"A test targets two modes. At three candidate sensors their shapes are, row by row (mode 1, mode 2), "
        f"{shown}. What is sensor {i + 1}'s effective independence E<sub>{i + 1}</sub>?",
        e,
        f"E<sub>j</sub> = φ<sub>j</sub>ᵀ(ΦᵀΦ)⁻¹φ<sub>j</sub>, the projector's diagonal. ΦᵀΦ = [{sig(a, 6)}, {sig(b, 6)}; {sig(b, 6)}, {sig(c, 6)}], "
        f"determinant {sig(det, 6)}, so E<sub>{i + 1}</sub> = ({sig(c, 6)}·{_par(p)}² − 2·{_par(b)}·{_par(p)}·{_par(q)} + "
        f"{sig(a, 6)}·{_par(q)}²)/{sig(det, 6)} = {number(e)}. The three add up to 2, the number of targets.",
    )


def _mac_pair(rng: np.random.Generator) -> Question:
    while True:
        a = tuple(float(pick(rng, (1, 2, 3))) for _ in range(3))
        b = tuple(float(pick(rng, (-2, -1, 1, 2))) for _ in range(3))
        if abs(np.dot(a, b)) > 0:
            break
    m = mac(np.array(a), np.array(b))
    dot, aa, bb = float(np.dot(a, b)), float(np.dot(a, a)), float(np.dot(b, b))
    return Question(
        f"Two modes measured at three sensors read ({sig(a[0], 6)}, {sig(a[1], 6)}, {sig(a[2], 6)}) and ({sig(b[0], 6)}, {sig(b[1], 6)}, "
        f"{sig(b[2], 6)}). What is their MAC?",
        m,
        f"MAC = (φ<sub>1</sub>ᵀφ<sub>2</sub>)² / (φ<sub>1</sub>ᵀφ<sub>1</sub> · φ<sub>2</sub>ᵀφ<sub>2</sub>) = "
        f"{_par(dot)}² / ({sig(aa, 6)} × {sig(bb, 6)}) = {number(m)}. Near 1, the two would look alike at these sensors.",
    )


def _excite_point(rng: np.random.Generator) -> Question:
    while True:
        shapes = [tuple(float(pick(rng, (-1, -0.6, -0.2, 0, 0.3, 0.7, 1))) for _ in range(2)) for _ in range(4)]
        worst = [min(abs(x), abs(y)) for x, y in shapes]
        best = int(np.argmax(worst))
        if sorted(worst)[-1] > sorted(worst)[-2] + 0.05:  # one clear choice
            break
    shown = "; ".join(f"point {k + 1}: ({sig(x, 6)}, {sig(y, 6)})" for k, (x, y) in enumerate(shapes))
    return Question(
        f"Two target modes' shapes at four points where a shaker could go are {shown}. Which point drives both best?",
        best + 1,
        "The one whose smaller |φ| over the targets is the largest: "
        + ", ".join(f"{sig(w, 6)}" for w in worst)
        + f", so point {best + 1}. A point near a node of either mode would hardly drive it, whatever the other.",
    )


PROBLEMS = tuple(
    Problem(key, title, "planning_page", f"See {page_link('planning_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("one-mode-share", "EfI with one target", "efi", "Effective independence", _one_mode_share),
        ("bunched", "Predict: bunched sensors", "aliasing", "Noise and spatial aliasing", _bunched),
        ("ods-at-mode", "Predict: an ODS at a mode", "ods", "Operational deflection shapes", _ods_at_mode),
        ("reference", "Where the reference goes", "reference", "Measuring an ODS", _reference),
        ("hand-spec", "Spec: three sensors by hand", "efi", "Effective independence", _hand_spec),
        ("two-mode-share", "EfI with two targets", "efi", "Effective independence", _two_mode_share),
        ("mac-pair", "The MAC of two shapes", "aliasing", "Noise and spatial aliasing", _mac_pair),
        ("excite-point", "Where to put the shaker", "exciting", "Where to excite", _excite_point),
    )
)

TIPS = {
    "targets": "<p>How many of the lowest modes the test is to identify.</p>",
    "sensors": "<p>How many sensors: at least one per target, or the modes can't be told apart.</p>",
    "method": "<p>Effective independence drops, one at a time, the candidate that adds least to the Fisher "
    "information det(ΦᵀΦ); weighted by the driving-point residue it favors where the response is large; or "
    "spread them evenly, or pick them by hand: click a mass's sensor spot on the chain.</p>",
    "element": "<p>The mass, spring and damper the boxes below set, and the free body shows. Click a mass on the "
    "chain to pick it.</p>",
    "element_m": "<p>The picked mass. It changes as the chain runs, keeping its momentum: the ODS starts building "
    "again.</p>",
    "element_k": "<p>The spring below the picked mass (between it and the one before, or the wall).</p>",
    "element_c": "<p>The damper below the picked mass.</p>",
    "force": "<p>The mass the operating force acts on (the machine's unbalance, say).</p>",
    "hz": "<p>The operating frequency: the ODS is the chain's deflection there.</p>",
    "at_mode": "<p>Set the frequency to a natural frequency.</p>",
    "reference": "<p>The reference sensor an ODS is measured against: each ratio X<sub>j</sub>/X<sub>ref</sub>.</p>",
}
CHAIN_TIP = (
    "<p>The chain, running under the operating force (the arrow). The squares above the masses are the sensors: "
    "click one's spot to put a sensor there or take it off (that places them by hand). The ring marks the "
    "reference sensor. Drag a handle to change a mass, spring or damper as it runs; click a mass to pick it.</p>"
)
FORCES_TIP = (
    "<p>The forces on the picked mass now: its springs', its dampers' and, on the driven mass, the force's.</p>"
)
TRACE_TIP = (
    "<p>The picked mass's displacement and the reference sensor's, the last seconds. A change is marked: the ODS "
    "is built again from there.</p>"
)
SHAPES_TIP = (
    "<p>The target modes (each scaled to largest 1) along the chain, and the sensors on them (the circles, and "
    "the gray lines). A mode with little movement at every sensor is hard to see.</p>"
)
ODS_TIP = (
    "<p>The operational deflection shape as the run builds it, period by period: the chain's deflection at the "
    "operating frequency at the instant it's largest (solid), and a quarter cycle later (dotted: zero for a real "
    "shape). Dashed: the mode most like it. The diamonds are what the sensors measure, as ratios to the reference "
    "(the square); the triangle is the force.</p>"
)
SPECTRUM_TIP = (
    "<p>Every mass's steady response per newton of force over frequency, the operating frequency dashed. The dots "
    "are the ODS built so far at that frequency: they climb onto the curves as the run settles.</p>"
)
PARTS_TIP = "<p>Each mode's share of the ODS: φ<sub>r</sub>p<sub>r</sub>'s largest entry against the ODS's.</p>"
STEPS_TIP = (
    "<p>Effective independence's eliminations: every candidate's share at each step, the dropped one in red.</p>"
)
COMPARE_TIP = "<p>This placement beside the methods', with as many sensors: information, noise and aliasing.</p>"
AUTO_TIP = "<p>The target modes against each other at the sensors: an off-diagonal near 1 is spatial aliasing.</p>"
RESET_TIP = "<p>Back to rest at t = 0, the chain as it is.</p>"

NOTES_HTML = load_notes("test_planning", figures=planning_figures.FIGURES, trials=trials_html(TRIALS))
