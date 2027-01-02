"""Model updating's trials, practice problems, tips and notes (#478 Phase 5): Qt-free, so they gather and export
without the page (`links.NOTES_MODULES`).

A trial is an `UpdatingState`: what it leaves empty the page works out from the chain it follows
(`view_models.updating.resolve`); its errors may be `changes` and scales, which `resolve` turns into factors. The
trials are on the chain as it is (the notes' numbers are the uniform chain's, the Simulation page's default). A
problem's numbers are printed round and its answer worked from them as printed; its `setup` is a state's fields, the
structure among them where it needs its own.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

from ..core.modal import mac_matrix, modal_analysis
from ..core.model import ChainSystem
from ..core.model_updating import Kind, Source, pair
from ..core.practice import Prediction, Problem, Question, Requirement, at_most, number, pick
from ..view_models.text import number as sig
from ..view_models.updating import TAB_SENSORS, TAB_UPDATING, UpdatingState
from . import updating_figures
from .links import load_notes, page_link
from .trials_text import trials_html

UNIFORM = ChainSystem.uniform()

TIPS = {
    "source": "<p><b>Virtual modal test</b>: a hammer on m1, every mass's displacement measured with a little "
    "noise, H1 averaged, LSCF's stable poles and LSFD's shapes, as on the <i>Virtual modal test</i> page: "
    "its modes carry its errors, and the weakest may be missed. <b>Exact modes + noise</b>: every mode, "
    "with a little noise on its frequency, damping and shape.</p>",
    "sensors": "<p>The masses with a sensor. The test's shapes, and the model's, are compared there only.</p>",
    "again": "<p>Measure again: the same structure, other noise.</p>",
    "mode": "<p>The test mode both chains are driven at, on m1: the structure sits on its resonance, a quarter "
    "period behind the force; the model, if its paired mode is elsewhere, swings less and ahead of it or further "
    "behind.</p>",
    "element": "<p>The model's element whose mass, spring and damper the boxes show, and whose mass's forces are "
    "drawn. Click a mass, spring or damper on the model to pick it, or drag its handle there: the model carries on "
    "from where it is. The structure, the thing tested, isn't yours to change here.</p>",
    "element_m": "<p>The model's picked mass, changed as it runs: a heavier one keeps its momentum. The factor is "
    "the model's over the structure's: 1 is the truth, which only this page can know.</p>",
    "element_k": "<p>The model's picked spring (spring 1 to the base), changed as it runs: its stretch is kept.</p>",
    "element_c": "<p>The model's picked damper, changed as it runs.</p>",
    "kinds": "<p>The parameters an <i>Update</i> press changes: every spring, every mass, every damper of the "
    "model, each by a factor.</p>",
    "fit": "<p>What the update fits besides the paired frequencies: the shapes at the sensors, and the measured "
    "damping ratios (the only thing the dampers move).</p>",
    "regularization": "<p>λ adds λ²‖ln p‖² to what each step minimizes: it holds the parameters near where the "
    "updating started, and settles what the data can't (a direction no measurement sees).</p>",
    "update": "<p>One Gauss–Newton step on the parameters' logarithms, from the model's sensitivities, applied to "
    "the model as it runs. Press again for the next; a change by hand starts the updating again from there.</p>",
}
SPEED_TIP = "<p>Simulated seconds per second. The model's response settles in about a minute.</p>"
RESET_TIP = "<p>Back to rest at t = 0, the model as it is.</p>"
CHAINS_TIP = (
    "<p>The structure (above, the thing tested; the squares are its sensors) and the model (below, yours), both "
    "driven on m1 at the picked test mode's frequency and drawn to one scale. Click an element of the model to pick "
    "it; drag a mass's, spring's or damper's handle to change it as it runs.</p>"
)
FORCES_TIP = (
    "<p>The forces on the model's picked mass now, a row each: the spring and the damper below it and above, and, "
    "on m1, the drive. The dashed row is their sum, m·ẍ.</p>"
)
TRACE_TIP = (
    "<p>The picked mass's displacement in the structure and in the model. At resonance the structure is a quarter "
    "period behind the force; a dashed line marks a change.</p>"
)
MAC_TIP = (
    "<p>MAC of each test shape (rows) with each model shape (columns), at the sensors: "
    "|ψ<sup>H</sup>φ|²/(ψ<sup>H</sup>ψ φ<sup>T</sup>φ). The pairs are outlined.</p>"
)
PAIRS_TIP = (
    "<p>Each test mode, the model mode it pairs with (best MAC first, at least 0.5), and the frequency error, "
    "colored: green within 1 %, amber 3 %.</p>"
)
ERROR_TIP = (
    "<p>Each pair's frequency error, model over test. A model uniformly too stiff or too heavy moves every mode "
    "alike; a local error moves some modes more than others.</p>"
)
AUTO_TIP = (
    "<p>The test's shapes against each other. Distinct modes should be orthogonal-looking (small "
    "off-diagonal MAC); with too few or badly placed sensors different modes look alike: spatial "
    "aliasing.</p>"
)
COMAC_TIP = (
    "<p>COMAC per sensor: how well the paired shapes agree there, over all the pairs, "
    "(Σ|ψ<sub>i</sub>φ<sub>i</sub>|)²/(Σ|ψ<sub>i</sub>|² Σφ<sub>i</sub>²), each test shape scaled onto its "
    "model shape first. Low where the shapes disagree.</p>"
)
FACTOR_TIP = (
    "<p>Each parameter's model value over the structure's, press by press: 1 is the truth, which only "
    "this page can know. Springs solid, masses dashed, dampers dotted, in their mass's color.</p>"
)
COST_TIP = "<p>The residual's size, test minus model, after each press.</p>"
SENSITIVITY_TIP = (
    "<p>∂ln f<sub>r</sub>/∂ln p: how much each model mode's frequency changes for a change in each parameter. A "
    "spring's is half its share of the mode's strain energy, a mass's minus half its share of the kinetic energy. "
    "A parameter no mode is sensitive to can't be updated from frequencies.</p>"
)


def _trial(name: str, note: str, **fields) -> UpdatingState:
    return UpdatingState(name, note, **fields)


TRIALS = (
    _trial(
        "One mass 20 % too heavy",
        "The model's <m>m<sub>2</sub></m> is 1.2 times the structure's: <then>its frequencies are too low, by 1.8, 3.2, 0.5 and 3.5 %, and "
        "driven at the test's mode 1 it lags further behind than the structure. A mass error and a spring error "
        "both just move the frequencies; which one it is, and where, takes the pattern of the errors over the modes.",
        changes=(("m", 1, 1.2),),
    ),
    _trial(
        "Every spring 10 % too soft",
        "Every frequency is <m>√0.9</m> − 1 = −5.1 % off, and every shape exactly right: a uniform stiffness (or mass) "
        "error scales the frequencies and leaves the shapes alone, so the MACs see nothing.",
        scale_springs=0.9,
        predict=Prediction(
            "Every spring of the model 10 % too soft. What do the MACs between the test's shapes and the model's say?",
            (
                "They drop evenly, to about 0.9",
                "They drop most for the highest modes",
                "Nothing: they stay at about 1",
            ),
            2,
            why=(
                "Every spring alike scales K, which scales every frequency and leaves every shape: the MACs stay at 1.",
                "K scaled by 0.9 has exactly the same modes, high or low: only the frequencies move.",
                "",
            ),
        ),
    ),
    _trial(
        "Dampers twice too strong",
        "The model's dampers are twice the structure's: its damping ratios are double the test's, its frequencies "
        "and shapes don't move, and driven at mode 1 it swings about half as far, in step. Press <i>Update</i> a few "
        "times: the dampers, fitted to the hammer test's damping ratios, come back to within 15 % of the truth; "
        "the test's <m>ζ</m> are its least accurate numbers.",
        scale_dampers=2.0,
        source=Source.HAMMER,
        kinds=(Kind.DAMPER,),
        shapes=False,
        damping=True,
        tab=TAB_UPDATING,
        predict=Prediction(
            "The model's dampers twice the structure's. What happens to its frequencies against the test's?",
            (
                "The higher modes' fall most",
                "They all rise",
                "They all fall",
                "They don't move",
            ),
            3,
            why=(
                "Damping lowers a damped frequency only by <m>√(1 − ζ²)</m>, a tiny amount when it's light: the frequencies "
                "stay.",
                "The undamped frequencies depend only on M and K, and light damping hardly moves the damped ones: "
                "only the damping ratios show it.",
                "The undamped frequencies depend only on M and K, and light damping hardly moves the damped ones: "
                "only the damping ratios show it.",
                "",
            ),
        ),
    ),
    _trial(
        "Two sensors",
        "<m>k<sub>3</sub></m> 30 % too stiff, every mode measured, but on <m>m<sub>1</sub></m> and the last mass only. Each shape is now two numbers, "
        "and four modes can't all look different in two: modes 2 and 4 have an auto-MAC of 0.91 without noise "
        "(spatial aliasing), and only their frequencies tell them apart.",
        changes=(("k", 2, 1.3),),
        sensors=(0, -1),
        tab=TAB_SENSORS,
        predict=Prediction(
            "Every mode measured, but with sensors on <m>m<sub>1</sub></m> and the last mass only. What does the test's auto-MAC show?",
            (
                "Every off-diagonal term exactly 0",
                "Every mode still looks distinct",
                "Some modes look alike: high off-diagonal terms",
            ),
            2,
            why=(
                "Zeros need enough sensors to show the shapes are distinct. Seen in two numbers, four modes can't all "
                "differ: modes 2 and 4 reach 0.91.",
                "Two numbers can't keep four shapes apart: modes 2 and 4 look alike, an auto-MAC of 0.91 (spatial "
                "aliasing).",
                "",
            ),
        ),
    ),
    _trial(
        "No error: the test's own noise",
        "The model is exactly the structure, and the two swing in step. <then>Every difference left in the table is the "
        "test's: its frequencies within 0.3 %, and the highest mode it finds (mode 3) at a MAC of only 0.92, its "
        "curve fit's error. The model can't be correlated more finely than that.",
        source=Source.HAMMER,
    ),
    _trial(
        "Update: find the stiff spring",
        "<m>k<sub>3</sub></m> 30 % too stiff, the springs updated against the hammer test's three frequencies and shapes: press "
        "<i>Update</i> and watch the model close in on the structure, from well ahead of it to a little behind. <then><m>k<sub>3</sub></m> "
        "comes down from 1.30 to 1.02 in a few presses, and the other springs stay within 3.5 % of the truth. What is left is the test's: its shapes' "
        "errors pull the springs a little.",
        changes=(("k", 2, 1.3),),
        source=Source.HAMMER,
        tab=TAB_UPDATING,
    ),
    _trial(
        "Update: masses too, not unique",
        "Springs and masses updated together against every mode: press <i>Update</i> a few times. <then>The fit is near "
        "perfect, but every factor comes out 2 to 4 % high instead of <m>k<sub>3</sub></m> alone coming down. Scaling every mass and "
        "spring together changes no frequency and no shape: one singular value is 0, and the data can't fix that "
        "direction. Pin it with a known mass (untick masses) or regularization.",
        changes=(("k", 2, 1.3),),
        kinds=(Kind.SPRING, Kind.MASS),
        tab=TAB_UPDATING,
    ),
    _trial(
        "Update: regularized",
        "The same springs, regularization λ = 1: press <i>Update</i> a few times. <then>Each step is held near where the "
        "updating started, and <m>k<sub>3</sub></m> only comes down to 1.29: regularization trades the fit for the smallest change. "
        "It settles what the data can't, but here it keeps the model's error. Lower it and press again.",
        changes=(("k", 2, 1.3),),
        source=Source.HAMMER,
        regularization=1.0,
        tab=TAB_UPDATING,
    ),
)

# The opening: the model's k3 30 % too stiff, so there is something to see and to update.
OPENING = UpdatingState("", "", changes=(("k", 2, 1.3),))


def _uniform(n: int) -> dict:
    """The uniform chain of n masses, as a setup's structure."""
    s = ChainSystem.uniform(n)
    return dict(masses=tuple(s.masses), springs=tuple(s.stiffness), dampers=tuple(s.damping))


def _one_factor(n: int, element: int, factor: float) -> tuple[float, ...]:
    f = [1.0] * n
    f[element] = factor
    return tuple(f)


def _mac(rng: np.random.Generator) -> Question:
    while True:
        a, b = pick(rng, (0.5, 0.8, 1.2, 1.5)), pick(rng, (-1, -0.5, 0.5, 1, 1.5))
        c, d = pick(rng, (0.4, 0.8, 1, 1.5)), pick(rng, (-1.2, -0.6, 0.3, 0.9, 2))
        psi, phi = np.array([1.0, a, b]), np.array([1.0, c, d])
        value = float(mac_matrix(psi[:, None], phi[:, None])[0, 0])
        if 0.2 < value < 0.95:
            break
    dot, pp, ff = float(psi @ phi), float(psi @ psi), float(phi @ phi)
    return Question(
        f"A test shape ψ = (1, {sig(a, 6)}, {sig(b, 6)}) and a model shape φ = (1, {sig(c, 6)}, {sig(d, 6)}), at three sensors. What is their "
        "MAC?",
        value,
        f"MAC = (ψᵀφ)²/(ψᵀψ φᵀφ) = {number(dot)}²/({number(pp)} × {number(ff)}) = {number(value)}.",
        tolerance=0.01,
    )


def _uniform_error(rng: np.random.Generator) -> Question:
    springs = rng.integers(2) == 0
    factor = pick(rng, (0.8, 0.9, 1.1, 1.2, 1.44) if springs else (0.8, 0.9, 1.1, 1.25))
    ratio = math.sqrt(factor) if springs else 1 / math.sqrt(factor)
    what = "spring" if springs else "mass"
    way = "high" if ratio > 1 else "low"
    return Question(
        f"Every {what} of a model is {sig(factor, 6)} times the structure's. By how many percent are all its frequencies "
        f"too {way}?",
        100 * abs(ratio - 1),
        f"f ∝ √(k/m), and scaling every {what} scales every mode's frequency alike: "
        f"{'√' if springs else '1/√'}{sig(factor, 6)} = {number(ratio, 4)}, {number(100 * abs(ratio - 1))} % {way}. The shapes "
        "don't change at all.",
        unit="%",
        tolerance=0.01,
        setup=dict(
            **_uniform(4),
            spring_factors=(factor,) * 4 if springs else (),
            mass_factors=() if springs else (factor,) * 4,
        ),
    )


def _spring_share(rng: np.random.Generator) -> Question:
    share, change = pick(rng, (10, 20, 30, 40, 60)), pick(rng, (5, 10, 20))
    mode, spring = int(pick(rng, (1, 2, 3))), int(pick(rng, (1, 2, 3, 4)))
    rise = share / 100 / 2 * change
    return Question(
        f"Spring k{spring} holds {sig(share, 6)} % of mode {mode}'s strain energy. Made {sig(change, 6)} % stiffer, by how many "
        f"percent does mode {mode}'s frequency rise, to first order?",
        rise,
        f"∂ln f/∂ln k is half the spring's share of the strain energy: {sig(share / 200, 6)}. So Δf/f ≈ {sig(share / 200, 6)} × "
        f"{sig(change, 6)} % = {number(rise)} %.",
        unit="%",
        tolerance=0.01,
    )


def _mass_share(rng: np.random.Generator) -> Question:
    share, change = pick(rng, (10, 20, 30, 50)), pick(rng, (5, 10, 20))
    mode, mass_ = int(pick(rng, (1, 2, 3))), int(pick(rng, (1, 2, 3, 4)))
    fall = share / 100 / 2 * change
    return Question(
        f"Mass m{mass_} carries {sig(share, 6)} % of mode {mode}'s kinetic energy. Made {sig(change, 6)} % heavier, by how many "
        f"percent does mode {mode}'s frequency fall, to first order?",
        fall,
        f"∂ln f/∂ln m is minus half the mass's share of the kinetic energy: −{sig(share / 200, 6)}. So Δf/f ≈ "
        f"−{sig(share / 200, 6)} × {sig(change, 6)} % = −{number(fall)} %.",
        unit="%",
        tolerance=0.01,
    )


def _gauss_newton(rng: np.random.Generator) -> Question:
    f_test = pick(rng, (5, 8, 10, 12))
    off = pick(rng, (-6, -4, -3, 3, 4, 6))
    f_model = round(f_test * (1 + off / 100), 2)
    S = pick(rng, (0.2, 0.3, 0.4, 0.5))
    residual = math.log(f_test / f_model)
    step = residual / S
    r, d = (number(v).replace("-", "−") for v in (residual, step))
    factor = math.exp(step)
    return Question(
        f"A model's mode is at {sig(f_model, 6)} Hz, the test's at {sig(f_test, 6)} Hz, and ∂ln f/∂ln k = {sig(S, 6)} for the one spring "
        "being updated. By what factor does one Gauss–Newton step on ln k multiply that spring?",
        factor,
        f"The residual is ln(f<sub>test</sub>/f<sub>model</sub>) = ln({sig(f_test, 6)}/{sig(f_model, 6)}) = {r}; the step is that "
        f"over the slope, Δln k = {r}/{sig(S, 6)} = {d}, so k is multiplied by e<sup>{d}</sup> = {number(factor, 4)}.",
        tolerance=0.005,
    )


def _pairing(rng: np.random.Generator) -> Question:
    """A 3 × 3 MAC table where one test mode's best match is taken by a better pair first."""
    perm = rng.permutation(3)
    M = rng.uniform(0.02, 0.3, (3, 3))
    for i in range(3):
        M[i, perm[i]] = rng.uniform(0.86, 0.99)
    t = int(rng.integers(3))  # the test mode asked about
    other = (t + 1 + int(rng.integers(2))) % 3  # a test mode that takes t's second choice first
    M[t, perm[other]] = M[other, perm[other]] - 0.03  # t matches it well too, just not as well
    M[t, perm[t]] = min(M[t, perm[t]], M[t, perm[other]] - 0.05)  # and its own a little less: the greedy trap
    M = np.round(M, 2)
    pairs = pair(M, [1.0, 2.0, 3.0], [1.0, 2.0, 3.0])
    found = {p.test: p.model for p in pairs}
    answer = found.get(t, 3)
    rows = "; ".join(f"test {i + 1}: " + ", ".join(f"{v:.2f}" for v in M[i]) for i in range(3))
    owner = {model: test for test, model in found.items()}

    def wrong(i: int) -> str:
        if i == answer:
            return ""
        if i == 3:
            return (
                f"Test mode {t + 1} still has a MAC of {M[t, answer]:.2f} with model mode {answer + 1}, above 0.5, "
                "once the better pairs are taken."
            )
        if i in owner:
            s = owner[i]
            best = f"test mode {t + 1}'s best match, but " if i == perm[other] else ""
            return (
                f"Model mode {i + 1} is {best}taken first by test mode {s + 1}, whose MAC with it, "
                f"{M[s, i]:.2f}, is higher than {M[t, i]:.2f}."
            )
        return f"Test mode {t + 1}'s MAC with model mode {i + 1} is only {M[t, i]:.2f}."

    return Question(
        f"A MAC table, each test mode's row against model modes 1, 2 and 3: {rows}. Pairing best MAC first (none "
        f"under 0.5), which model mode does test mode {t + 1} pair with?",
        answer,
        f"The best MAC in the table, {M.max():.2f}, pairs first, then the best left, and so on. Test mode {t + 1}'s "
        f"highest MAC is with model mode {perm[other] + 1}, but test mode {other + 1} matches that one better and "
        f"takes it; test mode {t + 1} goes with "
        + (f"model mode {answer + 1}." if answer < 3 else "none: what's left is under 0.5."),
        choices=("Model mode 1", "Model mode 2", "Model mode 3", "None"),
        why=tuple(wrong(i) for i in range(4)),
    )


def _uniform_shapes(rng: np.random.Generator) -> Question:
    return Question(
        "Every mass of the model is 10 % too heavy. What do the MACs between the test's shapes and the model's say?",
        0,
        "Nothing: they stay at 1 (the test's noise aside), since scaling every mass scales every frequency by "
        "1/√1.1 and leaves every shape exactly as it was. Only the frequencies, all 4.7 % low (the test's noise "
        "aside), show the error.",
        choices=(
            "Nothing: they stay at about 1",
            "They drop most for the highest modes",
            "They drop evenly to about 0.9",
        ),
        why=(
            "",
            "Scaling every mass scales every frequency by 1/√1.1 and leaves every shape exactly as it was: the MACs "
            "stay at 1.",
            "The MAC compares shapes, not sizes: a uniform scale of the masses leaves the shapes alone, and the "
            "MACs at 1.",
        ),
        setup=dict(**_uniform(4), mass_factors=(1.1,) * 4),
        predict=True,
    )


def _dampers(rng: np.random.Generator) -> Question:
    return Question(
        "The model's dampers are half the structure's. What happens to its frequencies against the test's?",
        0,
        "They don't move (the paired frequencies agree to the test's noise): the undamped frequencies don't depend on "
        "the dampers, and light damping hardly moves the damped ones. Only the damping ratios, halved, show it.",
        choices=("They don't move", "They all rise", "They all fall", "The higher modes' rise most"),
        why=(
            "",
            "The undamped frequencies depend only on M and K, and light damping hardly moves the damped ones: only "
            "the damping ratios show it.",
            "The undamped frequencies depend only on M and K, and light damping hardly moves the damped ones: only "
            "the damping ratios show it.",
            "Damping lowers a damped frequency only by √(1 − ζ²), a tiny amount when it's light: the frequencies stay.",
        ),
        setup=dict(**_uniform(4), damper_factors=(0.5,) * 4),
        predict=True,
    )


def _two_sensors(rng: np.random.Generator) -> Question:
    return Question(
        "Four modes measured with sensors on m1, m2 and m4, one more than the trial's two. What does the test's "
        "auto-MAC show?",
        0,
        "Every mode still looks distinct: the largest off-diagonal term is 0.28, modes 1 and 4. Three numbers a "
        "shape can't keep four shapes orthogonal, but they keep these apart; two sensors left some looking alike.",
        choices=(
            "Every mode still looks distinct",
            "Some modes look alike: high off-diagonal terms",
            "Every off-diagonal term is exactly 0",
        ),
        why=(
            "",
            "Three sensors are enough here: the largest off-diagonal term is only 0.28 (modes 1 and 4). It was two "
            "that left modes looking alike.",
            "Four shapes seen at three points can't all be orthogonal there: the terms are small, up to 0.28, but "
            "not 0.",
        ),
        setup=dict(**_uniform(4), sensors=(0, 1, 3), tab=TAB_SENSORS),
        predict=True,
    )


def _least_moved(rng: np.random.Generator) -> Question:
    return Question(
        "The model's k3 is 30 % too stiff, on the uniform four-mass chain. Which mode's frequency is least affected?",
        2,
        "Mode 3, only 0.6 % high (the others 2.2, 4.1 and 6.6 %; the test's noise moves these a little): a spring "
        "moves a mode's frequency by half its share of the strain energy, and k3 hardly stretches in mode 3.",
        choices=("Mode 1", "Mode 2", "Mode 3", "Mode 4"),
        why=(
            "k3 stretches more in mode 1 than in mode 3: a spring moves a mode's frequency by half its share of the "
            "strain energy.",
            "k3 stretches more in mode 2 than in mode 3: a spring moves a mode's frequency by half its share of the "
            "strain energy.",
            "",
            "k3 stretches more in mode 4 than in mode 3: a spring moves a mode's frequency by half its share of the "
            "strain energy.",
        ),
        setup=dict(**_uniform(4), spring_factors=_one_factor(4, 2, 1.3), tab=TAB_UPDATING),
        predict=True,
    )


LOOK_ALIKE = 0.1  # the spec's largest off-diagonal auto-MAC


def _auto_mac(system: ChainSystem, sensors: tuple[int, ...], modes: int) -> float:
    """The largest off-diagonal MAC among the structure's first `modes` undamped shapes, at the sensors."""
    result = modal_analysis(ChainSystem(system.masses, system.stiffness, system.damping))
    shapes = np.column_stack([m.shape for m in result.modes[:modes]])[list(sensors)]
    if not len(sensors) or shapes.shape[1] < modes:
        return 1.0
    M = mac_matrix(shapes, shapes)
    return float(np.max(M[~np.eye(modes, dtype=bool)]))


def _sensor_spec(rng: np.random.Generator) -> Question:
    count = int(pick(rng, (3, 4)))
    n = int(pick(rng, (5, 6, 7, 8) if count == 3 else (6, 7, 8)))
    chain = _uniform(n)
    system = ChainSystem.uniform(n)
    best = min(itertools.combinations(range(n), count), key=lambda sub: _auto_mac(system, sub, count))

    def goal(t: UpdatingState):
        s = t.chain()
        uniform = (
            s is not None
            and s.n == n
            and all(
                np.allclose(a, b)
                for a, b in ((s.masses, system.masses), (s.stiffness, system.stiffness), (s.damping, system.damping))
            )
        )
        sensors = t.sensors or tuple(range(len(t.masses)))
        worst = _auto_mac(s, sensors, count) if s is not None else 1.0
        return (
            Requirement(f"The uniform chain of {n} masses", f"{len(t.masses)} masses", uniform),
            Requirement(f"No more than {count} sensors", f"{len(sensors)}", len(sensors) <= count),
            at_most(f"The largest auto-MAC between modes 1 to {count}", worst, LOOK_ALIKE),
        )

    names = ", ".join(f"m{i + 1}" for i in best)
    return Question(
        f"The uniform chain of {n} masses. Place no more than {count} sensors so that its first {count} modes all look "
        f"distinct: no off-diagonal auto-MAC between them above {sig(LOOK_ALIKE, 6)} (noise-free; the page's Auto-MAC tab "
        "shows the test's, with its noise).",
        0,
        f"Bunched together, sensors see every low mode as nearly the same smooth curve. Spread out, and off the "
        f"modes' nodes, they keep them apart: {names} gives {number(_auto_mac(system, best, count))}.",
        setup=dict(**chain, sensors=tuple(range(count)), tab=TAB_SENSORS),
        goal=goal,
        design=dict(**chain, sensors=best, tab=TAB_SENSORS),
    )


PROBLEMS = tuple(
    Problem(key, title, "updating_page", f"See {page_link('updating_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("mac", "A MAC", "mac", "The modal assurance criterion", _mac),
        ("uniform-error", "A uniform error", "shapes-blind", "What the shapes don't see", _uniform_error),
        ("spring-share", "A spring's sensitivity", "sensitivities", "Updating by sensitivities", _spring_share),
        ("mass-share", "A mass's sensitivity", "sensitivities", "Updating by sensitivities", _mass_share),
        ("gauss-newton", "A Gauss–Newton step", "sensitivities", "Updating by sensitivities", _gauss_newton),
        ("pairing", "Pairing by MAC", "mac", "The modal assurance criterion", _pairing),
        (
            "uniform-shapes",
            "Predict: a uniform error's MACs",
            "shapes-blind",
            "What the shapes don't see",
            _uniform_shapes,
        ),
        ("dampers", "Predict: dampers too strong", "shapes-blind", "What the shapes don't see", _dampers),
        ("two-sensors", "Predict: two sensors", "sensors", "Sensors", _two_sensors),
        ("least-moved", "Predict: the mode least moved", "sensitivities", "Updating by sensitivities", _least_moved),
        ("sensor-spec", "Spec: placing sensors", "sensors", "Sensors", _sensor_spec),
    )
)

NOTES_HTML = load_notes("model_updating", figures=updating_figures.FIGURES, trials=trials_html(TRIALS))
