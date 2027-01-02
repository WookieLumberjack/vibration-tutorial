"""Variability's course content (#478 Phase 5): its Things to try, practice problems, tips and notes.

The trials and problems are `view_models/variability.VariabilityState`s. The scatter trials set the uniform
four-mass chain and the Scatter tab; the ring trials set the ring of twelve blades running under its engine-order
force, dwelling at the tuned ring's resonance or sweeping through the band; their notes' numbers are the steady
response's, which the live one settles onto (or, swept, nears).

Working on it: `tests/test_variability_view.py` checks the trials' notes, `tests/test_practice.py` the problems,
`tests/numbers/test_numbers_variability.py` the notes' numbers.
"""

from __future__ import annotations

import math

import numpy as np

from ..core.model import ChainSystem
from ..core.practice import Prediction, Problem, Question, at_least, at_most, kept, number, pick, rounded
from ..core.variability import Ring, participation, ring_modes
from ..view_models.chain_state import elements
from ..view_models.text import number as sig
from ..view_models.variability import TAB_FORCED, TAB_MODES, TAB_SCATTER, VariabilityState
from . import variability_figures
from .links import load_notes, page_link
from .trials_text import trials_html

TWO_PI = 2.0 * math.pi
OPENING = VariabilityState("", "")


def _chain_trial(name: str, note: str, **fields) -> VariabilityState:
    return VariabilityState(name, note, tab=TAB_SCATTER, **fields).with_system(ChainSystem.uniform(4))


TRIALS = (
    _chain_trial(
        "5 % scatter in the springs",
        "Two hundred copies of the uniform chain, each spring scattered by 5 % (lognormal). <then>Each frequency "
        "scatters by about 1.4 % (mode 1: <m>σ<sub>f</sub></m> = 0.015 Hz on 1.105 Hz), and the first-order "
        "estimate from the modes' strain energies, <m>σ<sub>f</sub>/f</m> = ½<m>V<sub>k</sub></m>√Σ<m>s<sub>i</sub>²</m>, "
        "gives 1.44 % for every mode. The receptance's band is narrow between the peaks and wide at them: a sharp "
        "peak moves sideways, so at the nominal peak 5 % of the chains answer below 0.56 of it, and between the "
        "peaks a scattered one can arrive and raise the response.",
    ),
    _chain_trial(
        "Masses scatter too",
        "5 % on the masses as well as the springs: <then>the frequencies scatter by about 2 % (mode 1: "
        "<m>σ<sub>f</sub></m> = 0.022 Hz). Independent sources add in quadrature: √2 times the springs' alone.",
        mass=5.0,
    ),
    _chain_trial(
        "Damping scatter only",
        "30 % scatter on the dampers and none on the rest: the frequencies don't move at all, but the peaks "
        "do, by about the damping's scatter. The band only opens at the resonances.",
        stiffness=0.0,
        damping=30.0,
        predict=Prediction(
            "Only the dampers scatter, by 30 %; the masses and springs are exact. What do the natural frequencies do?",
            (
                "They all drop",
                "They scatter by about 30 %",
                "They scatter by about 15 %",
                "They don't move",
            ),
            3,
            why=(
                "Damping lowers a damped frequency only by √(1 − ζ²), and the scatter goes both ways; the natural "
                "frequencies, from M and K, stay.",
                "The undamped frequencies depend only on M and K, which are exact here: they don't move.",
                "That would be a stiffness scatter of 30 %, the frequency going as √k. The undamped frequencies "
                "depend only on M and K.",
                "",
            ),
        ),
    ),
    VariabilityState(
        "A tuned bladed disk",
        "Twelve identical blades, each on a spring to the disk, joined by springs of 5 % of theirs round the "
        "ring, driven by engine order 3 at its tuned resonance, 16.692 Hz. <then>Every blade answers alike, the force's "
        "wave going round. Its modes (Ring modes tab) are waves round the ring: 0 to 6 nodal diameters, all but "
        "the first and last in pairs, in a band from 15.9 to 17.4 Hz. Every mode moves 6 to 12 blades.",
        tab=TAB_MODES,
    ),
    VariabilityState(
        "Mistune one blade",
        "Blade 1 made 5 % softer, the rest as they were, with a 2 % coupling, driven at the tuned ring's engine "
        "order 3 resonance, 16.231 Hz. <then>The softer blade answers only 0.50 times the tuned ring's amplitude, and "
        "its neighbor, blade 2, takes 1.45 times: one blade's change moves the response onto another. Drag another "
        "blade's spring and watch the bars.",
        coupling=2.0,
        pattern=(-5.0,) + (0.0,) * 11,
        tab=TAB_FORCED,
    ),
    VariabilityState(
        "Weak coupling, 1 % mistuning",
        "The coupling cut to 0.5 % and each blade's stiffness scattered by 1 %: the scatter is now twice the "
        "coupling, the waves can't get past the blades that differ, and the lowest mode moves 1.3 blades "
        "(<m>P</m> = 1.3): it is one blade's. A mode localized on a few blades puts all the energy there.",
        coupling=0.5,
        mistuning=1.0,
        tab=TAB_MODES,
        predict=Prediction(
            "Twelve blades with 1 % mistuning, joined by springs of only 0.5 % of their own. How many blades does the"
            " lowest mode move?",
            ("All twelve", "About half of them", "About one"),
            2,
            ordered=True,
            why=(
                "That's the tuned assembly. With the mistuning twice the coupling the mode localizes onto about one blade.",
                "The mistuning is twice the coupling: waves can't get past the blades that differ, and the mode "
                "collapses onto about one.",
                "",
            ),
        ),
    ),
    VariabilityState(
        "Strong coupling, 1 % mistuning",
        "The same 1 % mistuning with a 20 % coupling: every mode still spreads over 6 to 12 blades. What "
        "matters is the mistuning over the coupling, not the mistuning alone.",
        coupling=20.0,
        mistuning=1.0,
        tab=TAB_MODES,
        predict=Prediction(
            "The same 1 % mistuning, but the coupling raised to 20 %. How many blades does the lowest mode move?",
            ("About one", "About half of them", "Most of the twelve"),
            2,
            ordered=True,
            why=(
                "Localization is set by the mistuning over the coupling. Against a 20 % coupling, 1 % is small: the "
                "modes spread over 6 to 12 blades.",
                "With a 20 % coupling every mode spreads over 6 to 12 blades, and the lowest over most of the twelve.",
                "",
            ),
        ),
    ),
    VariabilityState(
        "Forced response: one blade takes more",
        "Engine order 3 swept through the band on the ring with a 2 % coupling (Forced tab). <then>Tuned, every blade "
        "answers alike. With this 1 % pattern the worst blade peaks at 1.25 times the tuned one, and over 12 "
        "patterns the worst reaches 1.43 at 1 %, 1.56 at 2 % and 1.68 at 5 %, where the mistuning is of the order of "
        "the coupling: still below Whitehead's bound (1 + √<m>N</m>)/2 = 2.23. More mistuning helps again (1.38 at "
        "10 %): the blades decouple.",
        coupling=2.0,
        mistuning=1.0,
        sweep=True,
        speed=10.0,
        tab=TAB_FORCED,
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.
BLADE_HZ = Ring().blade_hz  # every ring's blade: 1 kg on 10 kN/m


def _uniform(n: int) -> dict:
    return elements(ChainSystem.uniform(n))


def _one_mass(rng: np.random.Generator) -> Question:
    cm, ck = pick(rng, (0, 2, 3, 5)), pick(rng, (2, 4, 5, 10))
    spread = 0.5 * math.hypot(cm, ck)
    return Question(
        f"A single mass on a spring: the mass scatters by {sig(cm, 6)} % and the spring by {sig(ck, 6)} % (coefficients of "
        "variation, independent). By how many percent does its natural frequency scatter, to first order?",
        spread,
        f"f ∝ √(k/m), so δf/f = ½(δk/k − δm/m): each source's share is half its own scatter, and independent ones add "
        f"in quadrature: ½√({sig(ck, 6)}² + {sig(cm, 6)}²) = {number(spread)} %.",
        unit="%",
        setup=dict(masses=(1.0,), springs=(400.0,), dampers=(2.0,), mass=cm, stiffness=ck),
    )


def _shares(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (3, 4, 5)))
    r = int(rng.integers(n))
    c = pick(rng, (2, 5, 10))
    system = ChainSystem.uniform(n)
    f, phi = system.modes()
    dphi = np.diff(phi, prepend=0.0, axis=0)
    shares = [rounded(float(v), 3) for v in dphi[:, r] ** 2 * system.stiffness / (TWO_PI * f[r]) ** 2]
    spread = 0.5 * c * math.sqrt(sum(v * v for v in shares))
    listed = ", ".join(number(v) for v in shares)
    return Question(
        f"In one mode of a chain, its {n} springs carry these shares of the strain energy: {listed}. Every spring "
        f"scatters by {sig(c, 6)} %, independently. By how many percent does the mode's frequency scatter, to first order?",
        spread,
        f"A spring's relative change moves ω² by its share s<sub>i</sub> of that change, and f by half of it, so "
        f"σ<sub>f</sub>/f = ½V<sub>k</sub>√Σs<sub>i</sub>² = ½ × {sig(c, 6)} × √{number(sum(v * v for v in shares))} = "
        f"{number(spread)} %. "
        "Less than the springs' own: the mode averages over them.",
        unit="%",
        setup=dict(**_uniform(n), stiffness=c),
    )


def _percentile(rng: np.random.Generator) -> Question:
    c = pick(rng, (5, 10, 20, 30))
    s2 = math.log(1 + (c / 100) ** 2)
    top = 100 * (math.exp(-s2 / 2 + 1.645 * math.sqrt(s2)) - 1)
    return Question(
        f"A spring's stiffness is lognormal with mean at its nominal value and a {sig(c, 6)} % coefficient of variation. "
        "How far above nominal is its 95th percentile?",
        top,
        f"ln k is normal with σ² = ln(1 + {sig(c / 100, 6)}²) = {number(s2)} and mean −σ²/2 (so the mean of k is "
        f"nominal): the 95th percentile is exp(−σ²/2 + 1.645σ) = {number(1 + top / 100, 4)}, {number(top)} % above.",
        unit="%",
    )


def _whitehead(rng: np.random.Generator) -> Question:
    n = int(pick(rng, (8, 12, 16, 24, 36, 48)))
    bound = (1 + math.sqrt(n)) / 2
    return Question(
        f"A bladed disk has {n} blades, lightly damped, driven by one engine order. At most how many times the tuned "
        "response can its worst blade see once mistuned?",
        bound,
        f"Whitehead's bound: (1 + √N)/2 = (1 + √{n})/2 = {number(bound)}.",
        tolerance=0.01,
        setup=dict(blades=n, coupling=2.0, mistuning=1.0, tab=TAB_FORCED),
    )


def _band(rng: np.random.Generator) -> Question:
    c = pick(rng, (1, 2, 5, 10, 20))
    fb = rounded(BLADE_HZ)
    top = fb * math.sqrt(1 + 4 * c / 100)
    return Question(
        f"A tuned ring of blades, each alone at {number(fb)} Hz, joined to its neighbors by springs of {sig(c, 6)} % of "
        "each blade's own. Where is the top of its band of modes?",
        top,
        f"The 0-nodal-diameter mode leaves the coupling springs unstretched, at the blade's {number(fb)} Hz; the "
        f"highest, neighbors in opposition, stretches each by twice the motion: f√(1 + 4k<sub>c</sub>/k) = "
        f"{number(fb)} × √{number(1 + 4 * c / 100)} = {number(top)} Hz.",
        unit="Hz",
        setup=dict(coupling=c, tab=TAB_MODES),
    )


def _participation(rng: np.random.Generator) -> Question:
    shape = [1.0, *(pick(rng, (-0.8, -0.5, -0.2, 0.2, 0.5, 0.8)) for _ in range(3))]
    shape[int(rng.integers(1, 4))] = pick(rng, (0.0, 0.1))
    p2 = sum(v * v for v in shape)
    p4 = sum(v**4 for v in shape)
    value = float(participation(np.array(shape)[:, None])[0])
    return Question(
        f"A mode of a ring of four blades has amplitudes {', '.join(number(v) for v in shape)}. What is its "
        "participation number?",
        value,
        f"(Σφ²)²/Σφ⁴ = {number(p2)}²/{number(p4)} = {number(value)} blades: 4 if all moved alike, 1 if only one did.",
        unit="blades",
    )


def _draws(rng: np.random.Generator) -> Question:
    e = pick(rng, (2, 5, 10))
    count = 1 + 1 / (2 * (e / 100) ** 2)
    return Question(
        f"Monte Carlo estimates a frequency's standard deviation from N scattered chains. About how many chains does "
        f"it take for that estimate's own scatter to be {sig(e, 6)} %?",
        count,
        f"A sample standard deviation from N normal draws scatters by about 1/√(2(N − 1)): N = 1 + 1/(2 × "
        f"{sig(e / 100, 6)}²) = {number(count)}.",
        unit="chains",
        tolerance=0.03,
    )


def _damping_only(rng: np.random.Generator) -> Question:
    return Question(
        "Only the dampers scatter, by 30 %; the masses and springs are exact. What do the chains' undamped mode "
        "shapes do?",
        0,
        "They don't change: the undamped shapes, like the frequencies, come from M and K alone (Kφ = ω²Mφ), and "
        "both are exact. The damping's scatter shows only in the peaks' heights, where the band opens.",
        choices=(
            "They don't change",
            "They scatter by about 15 %",
            "They scatter by about 30 %",
            "They localize onto one mass",
        ),
        why=(
            "",
            "Half the scatter is how a frequency follows a spring's (f ∝ √k), but no spring or mass scatters here, "
            "and the shapes come from M and K alone.",
            "The dampers don't enter Kφ = ω²Mφ, which sets the undamped shapes: with M and K exact, they stay.",
            "Localization needs the masses or springs to differ against a weak coupling; dampers don't enter the "
            "undamped modes at all.",
        ),
        setup=dict(**_uniform(4), stiffness=0.0, damping=30.0),
        predict=True,
    )


def _weak_coupling(rng: np.random.Generator) -> Question:
    return Question(
        "Sixteen blades with 2 % mistuning, joined by springs of only 1 % of their own. How many blades does the "
        "lowest mode move?",
        0,
        "About one (1.2): the mistuning is twice the coupling, the waves can't get past the blades that differ, and "
        "the mode collapses onto one blade. Tuned, it moves all sixteen.",
        choices=("About one", "About half of them", "All sixteen"),
        why=(
            "",
            "The mistuning is twice the coupling: waves can't get past the blades that differ, and the mode "
            "collapses onto about one.",
            "That's the tuned assembly. With the mistuning twice the coupling the mode localizes onto about one blade.",
        ),
        setup=dict(blades=16, coupling=1.0, mistuning=2.0, tab=TAB_MODES),
        predict=True,
    )


def _strong_coupling(rng: np.random.Generator) -> Question:
    return Question(
        "The same 2 % mistuning on sixteen blades, but the coupling raised to 20 %. How many blades does the lowest "
        "mode move?",
        0,
        "Nearly all sixteen (15.4), as tuned: what localizes a mode is the mistuning over the coupling (here 0.1), "
        "not the mistuning alone.",
        choices=("Nearly all sixteen", "About half of them", "About one"),
        why=(
            "",
            "What localizes a mode is the mistuning over the coupling, here 0.1: far too little, so it stays spread "
            "over all sixteen.",
            "That's weak coupling's case, the mistuning twice the coupling; at 20 % the ratio is 0.1 and the mode "
            "spreads over all sixteen.",
        ),
        setup=dict(blades=16, coupling=20.0, mistuning=2.0, tab=TAB_MODES),
        predict=True,
    )


def _spread(blades: int, coupling: float, mistuning: float) -> float:
    """The ring's lowest mode's participation number (couplings and mistuning in %)."""
    return float(participation(ring_modes(Ring(blades, coupling=coupling / 100, mistuning=mistuning / 100))[1])[0])


def _ring_spec(rng: np.random.Generator) -> Question:
    blades = int(pick(rng, (8, 12, 16)))
    mistuning = pick(rng, (1, 2, 5))
    ratio = pick(rng, (0.3, 0.4, 0.5))
    coupling = round(mistuning / ratio, 2)  # %, the design
    least = math.floor(10 * _spread(blades, 0.85 * coupling, mistuning)) / 10
    most = rounded(1.25 * coupling, 2)

    def goal(t: VariabilityState):
        return (
            kept("Blades", t.blades, blades),
            kept("Mistuning", t.mistuning, mistuning, "%"),
            at_least("Blades the lowest mode moves", _spread(int(t.blades), t.coupling, t.mistuning), least),
            at_most("Coupling", t.coupling, most, "%"),
        )

    return Question(
        f"A ring of {blades} blades with {sig(mistuning, 6)} % mistuning (the page's pattern). Choose the coupling between "
        f"them so that its lowest mode spreads over at least {number(least, 2)} blades, with the coupling springs no "
        f"more than {number(most)} % of the blades' own.",
        0,
        f"Localization is set by the mistuning over the coupling: the lowest mode moves {number(_spread(blades, coupling, mistuning))} "
        f"blades at a coupling of {number(coupling)} % (ratio {sig(ratio, 6)}), and fewer as the ratio grows: about "
        f"{number(0.85 * coupling)} % is the least that does it.",
        setup=dict(blades=blades, coupling=0.5, mistuning=mistuning, tab=TAB_MODES),
        goal=goal,
        design=dict(blades=blades, coupling=coupling, mistuning=mistuning, tab=TAB_MODES),
    )


PROBLEMS = tuple(
    Problem(key, title, "variability_page", f"See {page_link('variability_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("one-mass", "One mass's scatter", "scatter", "No two structures are alike", _one_mass),
        ("shares", "A mode's scatter", "scatter", "No two structures are alike", _shares),
        ("percentile", "A lognormal's percentile", "scatter", "No two structures are alike", _percentile),
        ("draws", "How many chains", "scatter", "No two structures are alike", _draws),
        ("band", "A ring's band of modes", "localization", "Mode localization", _band),
        ("participation", "A participation number", "localization", "Mode localization", _participation),
        ("whitehead", "Whitehead's bound", "mistuning", "Forced response of a mistuned disk", _whitehead),
        ("damping-only", "Predict: damping scatter", "scatter", "No two structures are alike", _damping_only),
        ("weak-coupling", "Predict: weak coupling", "localization", "Mode localization", _weak_coupling),
        ("strong-coupling", "Predict: strong coupling", "localization", "Mode localization", _strong_coupling),
        ("ring-spec", "Spec: a coupling that spreads", "localization", "Mode localization", _ring_spec),
    )
)

TIPS = {
    "cov": "<p>The coefficient of variation (σ over the mean) of each mass, spring or damper, drawn independently and "
    "lognormal.</p>",
    "count": "<p>How many scattered chains to draw.</p>",
    "blades": "<p>The number of blades round the disk: a new ring, at rest.</p>",
    "coupling": "<p>The springs between neighboring blades, as a share of each blade's own. Drag the handle on a "
    "coupling spring to change it as the ring runs.</p>",
    "mistuning": "<p>The scatter (σ) of the blades' stiffnesses: a pattern drawn at it, its mean removed. <i>Roll</i> "
    "draws another.</p>",
    "roll": "<p>Another pattern of blade stiffnesses at the same mistuning, as the ring runs.</p>",
    "eo": "<p>The engine order E: the force on blade j has phase 2πEj/N, a wave E times round the disk. It drives the "
    "tuned ring's E-nodal-diameter mode.</p>",
    "hz": "<p>The drive's frequency. It opens at the tuned ring's resonance for the engine order.</p>",
    "sweep": "<p>Sweep the drive slowly up through the band (0.01 Hz/s), keeping each blade's peak, instead of dwelling "
    "at one frequency.</p>",
    "blade": "<p>The blade whose forces and motion are shown, and whose stiffness the box below sets. A click on a "
    "blade picks it.</p>",
    "blade_k": "<p>The picked blade's stiffness, as a change from the tuned blade's 10 kN/m. Drag the handle on its "
    "spring to change it as the ring runs.</p>",
    "mode": "<p>Which of the ring's modes to draw, from the lowest.</p>",
}
RING_TIP = (
    "<p>The bladed disk running: each blade a mass on its spring to the disk, joined to its neighbors by the coupling "
    "springs, pushed by the engine-order force (arrows). Each blade is shaded by its share of the largest response. "
    "Drag a blade's spring (its handle) to change its stiffness, the coupling spring's handle to change the coupling; "
    "click a blade to pick it.</p>"
)
RESET_TIP = "<p>Back to rest at t = 0, the ring as it is.</p>"
FORCES_TIP = "<p>The forces on the picked blade now, + clockwise: they add up to its mass times its acceleration.</p>"
TRACE_TIP = (
    "<p>The picked blade's displacement, and the tuned ring's steady amplitude at this frequency either side "
    "(dashed).</p>"
)
BLADES_TIP = (
    "<p>Each blade's response over the tuned ring's: dwelling, its amplitude so far over the tuned ring's at this "
    "frequency; sweeping, its peak so far over the tuned ring's peak. 1 is the tuned ring; Whitehead's bound "
    "dotted.</p>"
)
FRF_TIP = (
    "<p>The receptance at the last mass from a force there: nominal (bold), the 5–95 % band of the scattered chains "
    "(shaded), and a few of them.</p>"
)
HIST_TIP = "<p>Each mode's frequency deviation in the scattered chains, with the first-order normal curve.</p>"
MODES_TIP = (
    "<p>Top: the chosen mode's blade amplitudes, tuned (outline) and this ring's (filled). Bottom: how many blades "
    "each mode moves (participation number).</p>"
)
FORCED_TIP = (
    "<p>Top: each blade's steady amplitude under the engine-order force over the band, this ring's (thin) and tuned "
    "(dashed). Bottom: the worst blade's peak over the tuned one against the mistuning, the mean and worst of the "
    "patterns, this ring's (the large dot), and Whitehead's bound.</p>"
)

NOTES_HTML = load_notes("variability", figures=variability_figures.FIGURES, trials=trials_html(TRIALS))
