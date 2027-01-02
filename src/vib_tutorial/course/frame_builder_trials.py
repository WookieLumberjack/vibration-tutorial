"""The Frame builder page's Things to try, practice problems and tips: its trials (each a `FrameState`, the page's
state, `view_models/frame_builder.py`) and their frames, the problems, each worked from its printed numbers with
core/frame.py and core/frame_response.py, and the controls' tips and the canvas's tools' hints, here so the egui port
reads them through `course/native_data.py`.

`FramePage.apply_trial` applies a trial; the page re-exports `TRIALS` and `PROBLEMS`, where the practice window and
the Theory tab look for them. `tests/numbers/test_numbers_frame_builder.py` checks the trials' numbers, `tests/test_practice.py`
the problems.
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np

from ..core.frame import (
    TWO_PI,
    Element,
    Frame,
    FrameError,
    Kind,
    Node,
    Section,
    Support,
    Theory,
    assemble,
    cantilever,
    modes,
    portal,
    simply_supported,
    storeys,
    warren,
)
from ..core.frame_response import formulations, rayleigh
from ..core.practice import Prediction, Problem, Question, Requirement, at_least, kept, number, pick
from ..view_models.frame_builder import (
    TAB_ASSEMBLY,
    TAB_FORMULATIONS,
    TAB_RESPONSE,
    Color,
    FrameState,
    Matrix,
    Start,
)
from ..view_models.text import number as sig
from . import frame_figures
from .links import load_notes, page_link
from .trials_text import trials_html

SQUARE = Frame(
    (Node(0.0, 0.0, Support.PINNED), Node(1.0, 0.0, Support.PINNED), Node(1.0, 1.0), Node(0.0, 1.0)),
    tuple(Element(Kind.BAR, i, j) for i, j in ((0, 1), (1, 2), (2, 3), (3, 0))),
)
DEEP = Section(depth=0.2, width=0.05)
FIRST_FLOOR_DAMPER = Element(Kind.DAMPER, 2, None, value=5000.0, anchor=(-0.5, 1.0))
# Den Hartog's absorber, 0.25 kg: μ = 0.25/4.91 = 5.1 % of the four-beam cantilever's first mode's modal mass at the tip
TUNED = (
    dataclasses.replace(cantilever(1.0, 4), zeta=0.01)
    .with_node(1.0, 0.25, Support.GUIDED_Y)
    .with_element(Element(Kind.SPRING, 4, 5, value=15.6e3))
    .with_element(Element(Kind.DAMPER, 4, 5, value=16.0))
    .with_element(Element(Kind.MASS, 5, value=0.25))
)

# ------------------------------------------------------------------ the page's tips (the egui port reads them too)
TIPS = {
    "x": "<p>The node's position, x across.</p>",
    "y": "<p>The node's position, y up.</p>",
    "support": "<p>Which of the node's DOFs (u, v, θ) a support holds: pinned holds u and v, a roller one of them, "
    "clamped all three, guided one translation and the turn.</p>",
    "point_mass": "<p>A point mass at the node (0: none). It adds m to its u and v on M's diagonal.</p>",
    "point_inertia": "<p>The point mass's rotary inertia J about the node, on its θ.</p>",
    "torsion": "<p>A torsion spring from the node's turn to the ground (0: none), on its θ in K.</p>",
    "torsion_c": "<p>A torsion damper from the node's turn to the ground (0: none), on its θ in C.</p>",
    "kind": "<p>A beam bends and stretches (three DOFs a node); a bar only stretches: its ends are pinned.</p>",
    "material": "<p>Steel (210 GPa, 7850 kg/m³), aluminum (70 GPa, 2700) or titanium (114 GPa, 4430).</p>",
    "shape": "<p>The section: a rectangle, or a round tube (solid when its wall is half its diameter).</p>",
    "depth": "<p>The section's depth in the frame's plane (a tube's outer diameter): I grows as its cube.</p>",
    "width": "<p>The rectangle's width, out of the plane.</p>",
    "wall": "<p>The tube's wall thickness.</p>",
    "divide": "<p>Cut the member into this many equal members, adding nodes between (the run stops: its DOFs "
    "change).</p>",
    "value": "<p>The spring's stiffness or the damper's coefficient.</p>",
    "lumped": "<p>Consistent mass comes from the same shape functions as the stiffness (Rayleigh–Ritz: the "
    "frequencies are upper bounds); lumped puts half each member's mass at each end.</p>",
    "theory": "<p>Euler–Bernoulli beams bend only; Timoshenko's also shear, and their sections' turning has "
    "inertia, which matters for deep beams and high modes.</p>",
    "grid": "<p>The spacing new nodes snap to.</p>",
    "matrix": "<p>The matrix the Assembly tab shows.</p>",
    "free_only": "<p>List only the free DOFs: the matrix the eigenproblem solves.</p>",
    "color": "<p>Shade each member by its axial force (tension and compression in two colors) or its bending "
    "moment, from its stiffness and its ends' moves, as it runs: the darker, the nearer the largest since the "
    "last pluck, tap or change.</p>",
    "zeta": "<p>Rayleigh damping C = αM + βK, with this ζ at the first two modes (between them it's less, "
    "beyond them more). It's proportional: on its own it leaves the modes real. The dampers come on top.</p>",
    "shake": "<p>A shaker on one DOF of a node, F sin 2πft: the arrow on the canvas. Its frequency is the line on "
    "the Response tab; drag it there.</p>",
    "drive_at": "<p>The node and the DOF the shaker drives (a moment on a turn).</p>",
    "force": "<p>The shaker's force amplitude: N, N·m on a turn.</p>",
    "freq": "<p>The shaker's frequency.</p>",
    "out_at": "<p>The node and the DOF the Response tab plots (the square on the canvas).</p>",
}
TABLE_TIP = (
    "<p>The modes: each one's frequency and how its strain energy splits between the members' stretching, their "
    "bending (and shear), and the springs. Click a row to set the frame swinging in that mode.</p>"
)
FORMS_TIP = (
    "<p>Each undamped mode (its f and the conventional ζ = φᵀCφ/2ω) beside the state space's mode that pairs "
    "with it (|λ|/2π and −Re λ/|λ|), and how complex that is: MPC 1 for a real mode. Click a row to set the frame "
    "swinging in that damped mode.</p>"
)
ASSEMBLY_TIP = (
    "<p>The global matrix over every DOF: tinted, the picked element's share Tᵀk'T; grayed and struck out, the "
    "DOFs a support holds or no element touches. A dot is an exact zero. Under it, the picked element's own "
    "matrices.</p>"
)

# what each of the canvas's tools does, by its name
TOOL_HINTS = {
    "Hand": "Drag a node to pull it, and let go: a pluck. Click a node to tap it. The other tools build.",
    "Select": "Click a node or an element to edit it on the left; drag a node to move it. Delete removes it.",
    "Node": "Click the grid to place a node.",
    "Beam": "Click two nodes (or grid points, which become nodes) to join them with a beam; keep clicking to "
    "go on from the last. Esc or a right click stops.",
    "Bar": "Click two nodes (or grid points) to join them with a bar (pinned ends: it only stretches). Esc or "
    "a right click stops.",
    "Spring": "Click a node, then another node, or a grid point to anchor it to the ground there.",
    "Damper": "Click a node, then another node, or a grid point to anchor it to the ground there.",
    "Torsion spring": "Click a node to add a torsion spring from its turn to the ground.",
    "Mass": "Click a node to add a point mass there.",
    "Support": "Pick a support, then click a node to give it that support (click again to free it).",
}

CANVAS_TIP = (
    "<p>The frame on its grid, moving (exaggerated: the readout below says how much). Pick a tool above: the "
    "Hand plucks and taps it, the others build it. Dotted: the frame at rest. Shaded: each member's force; arrows "
    "at the supports, their reactions. Numbers are the nodes'.</p>"
)


TRIALS = (
    FrameState(
        "A cantilever in four beams",
        "A steel beam 50 × 50 mm, 1 m long, clamped at its left end and cut into four beam elements, swinging in "
        "its first mode: <then>41.78, 262.1 and 738.7 Hz, against Euler's exact 41.78, 261.8 and 733.1. Each is a little "
        "high, the higher ones more: the mesh is a Rayleigh–Ritz model, so it can only be too stiff. Mode 4 (1301 "
        "Hz) stretches it: all its strain energy is axial. Drag the tip and let go, or click a node to tap it: the "
        "shading is the bending moment, largest at the root. The first beam is picked: its matrices are under K, "
        "tinted where they land.",
        frame=cantilever(1.0, 4),
        picked=0,
        grid=0.125,
    ),
    FrameState(
        "A portal frame: sway",
        "Two columns 1.5 m high and a girder 2 m long, 50 × 50 mm steel, the bases clamped: the first mode, 14.90 "
        "Hz, sways the girder sideways on its columns, which bend in double curvature, their moment largest at "
        "both ends. Pin the bases (Select a base, Support on the left) and it drops to 6.78 Hz: the columns now "
        "bend in single curvature, like cantilevers held at the top by the girder.",
        frame=portal(2.0, 1.5, 4),
        predict=Prediction(
            "The portal frame, its bases clamped, sways at 14.90 Hz. If its bases were pinned instead, what would the"
            " sway mode do?",
            (
                "Fall to 0 Hz: a mechanism",
                "Hardly change",
                "Rise",
                "Fall to about half",
            ),
            3,
            why=(
                "Pinned bases let the columns' feet turn, but the girder's rigid joints still hold the frame square: "
                "it sways more easily, not freely.",
                "Clamped, the columns bend in double curvature; pinned, as cantilevers held at the top, far softer: "
                "6.78 Hz.",
                "Freeing the bases to turn takes stiffness away; it can't add any.",
                "",
            ),
        ),
    ),
    FrameState(
        "A Warren truss: bars only",
        "Four bays of 1 m, 0.8 m high, 50 × 50 mm steel bars, pinned at the left and on a roller at the right. A "
        "bar carries no moment, so nothing turns its nodes: their nine turns are unused, struck out with the "
        "supports' three DOFs, leaving 2 × 9 − 3 = 15. <then>The first mode, 112.6 Hz, bends the truss as a whole, but "
        "every bar only stretches: its strain energy is all axial. The shading is each bar's force, tension and "
        "compression in turn: as the truss sags, the bottom chord pulls and the top chord pushes.",
        frame=warren(),
        grid=0.1,
        color=Color.AXIAL,
    ),
    FrameState(
        "A square of bars",
        "Four bars, the bottom two corners pinned: four free DOFs, but mode 1 is at 0 Hz, a parallelogram folding "
        "with no bar stretching. Tap a top corner and it folds away, never coming back. Maxwell's count, "
        "<m>2j = b + r</m> (2 × 4 = 4 + 4), says it might be rigid, but the bottom bar joins two pins and holds "
        "nothing (a state of self-stress): the count is needed, not enough. Add a diagonal (the Bar tool, node 1 "
        "to node 3) and the first mode is at 276.9 Hz.",
        frame=SQUARE,
        start=Start.REST,
        color=Color.AXIAL,
        predict=Prediction(
            "Four bars make a square, its bottom two corners pinned. How many of its modes are at 0 Hz?",
            (
                "Four",
                "Two",
                "None",
                "One",
            ),
            3,
            why=(
                "The three bars that work hold three of the top joints' four DOFs; only one, the fold into a "
                "parallelogram, is free.",
                "The three bars that work leave one of the top joints' four DOFs free: a single fold into a "
                "parallelogram.",
                "Maxwell's count (8 = 4 + 4) is needed but not enough: the bottom bar between two pins does nothing, "
                "and the square folds into a parallelogram.",
                "",
            ),
        ),
    ),
    FrameState(
        "Two stories: the chain again",
        "Columns 50 × 20 mm, 1 m high, clamped; floors 1.5 m long, 100 × 20 mm, with 100 kg on each. <then>The two sway "
        "modes are at 3.44 and 9.14 Hz. As a chain (the Simulation page's) each story is "
        "<m>k = 2 × 12EI/L<sub>c</sub><sup>3</sup></m> = 168 kN/m (<m>L<sub>c</sub></m> = 1 m, a column's height), and "
        "each floor 131.4 kg "
        "(its 100 kg, the 23.6 kg floor beam, and half the columns, 7.9 kg): 3.52 and 9.21 Hz. The frame's are a "
        "little lower: its floors bend, so the columns' tops turn.",
        frame=storeys(),
    ),
    FrameState(
        "A damper in the first story",
        "The two-story frame, undamped, with a 5000 N·s/m damper from its first floor to the ground, swinging in "
        "its first damped mode. <then>The conventional model keeps <m>Φ<sup>T</sup>CΦ</m>'s diagonal: modes at 3.44 and "
        "9.14 Hz with <m>ζ</m> = 23.9 and 23.2 %. The state space's are at 3.64 and 8.65 Hz, with <m>ζ</m> = 24.6 "
        "and 23.7 %, and complex: MPC 0.796 and 0.833 (the floors swing out of step, and their points spread on "
        "the Argand plot). On the Response tab, at the damper's floor, the conventional FRF is off by 25.8 % of the "
        "exact peak. Delete the damper and give the frame Rayleigh damping instead (Damping <m>ζ</m>, on the left): "
        "every MPC is 1.000, and the two models agree.",
        frame=storeys().with_element(FIRST_FLOOR_DAMPER),
        tab=TAB_FORMULATIONS,
        start=Start.DAMPED,
        drive_node=2,
        drive_dof=0,
        force=10.0,
        freq_hz=3.6,
    ),
    FrameState(
        "Resonance from rest",
        "The cantilever with 1 % Rayleigh damping, shaken at its first mode, 41.78 Hz, by 100 N at its tip. <then>From "
        "rest the swing grows toward 14.8 mm, 48.5 times the static 0.305 mm (<m>1/2ζ</m> = 50 for one mode on "
        "its own). After 20 cycles (0.48 s) it has reached 10.6 mm: it grows as "
        "<m>1 − e<sup>−ζω<sub>1</sub>t</sup></m>, and <m>1/ζω<sub>1</sub></m> is 0.38 s. Drag the line on the "
        "Response tab off the peak and the swing beats, then settles far lower.",
        frame=dataclasses.replace(cantilever(1.0, 4), zeta=0.01),
        tab=TAB_RESPONSE,
        start=Start.REST,
        shake=True,
        drive_node=4,
        force=100.0,
        freq_hz=41.78,
        grid=0.125,
        predict=Prediction(
            "The cantilever with 1 % damping, shaken from rest at its first mode, swings toward 14.8 mm. After 20 "
            "cycles (0.48 s), how far has it got?",
            (
                "All the way, 14.8 mm",
                "Most of the way, 10.6 mm",
                "A tenth of the way, 1.5 mm",
            ),
            1,
            why=(
                "It grows as 1 − e^(−ζω₁t), and 1/ζω₁ is 0.38 s: 0.48 s takes it 72 % of the way, not all of it.",
                "",
                "With 1/ζω₁ = 0.38 s it builds faster than that: 0.48 s takes it 72 % of the way, 10.6 mm.",
            ),
        ),
    ),
    FrameState(
        "A tuned mass damper",
        "A 0.25 kg mass on a guide at the cantilever's tip, held by a 15.6 kN/m spring and a 16.0 N·s/m damper, "
        "with 1 % Rayleigh damping: Den Hartog's tuning for <m>μ</m> = 0.25/4.91 = 5.1 % of the first mode's modal "
        "mass at the tip, tuned to <m>f<sub>1</sub>/(1 + μ)</m> = 39.75 Hz with <m>ζ</m> = 12.8 %. <then>The tip's FRF "
        "has two nearly equal peaks, at 37.4 and 44.0 Hz, 5.61 and 5.53 times the static deflection, where the "
        "bare beam's is 48.5. The conventional model gives 3.74 and 3.86: the damper couples the two close modes "
        "strongly (MPC 0.833 and 0.596), the conventional model drops that, and its peaks are a third too low, "
        "on the unsafe side. Drag the shaker's line across the two peaks and watch the small mass work.",
        frame=TUNED,
        tab=TAB_RESPONSE,
        start=Start.REST,
        shake=True,
        drive_node=4,
        force=100.0,
        freq_hz=40.0,
        out=13,
        grid=0.125,
    ),
)

# ------------------------------------------------------------------ practice problems
# Each question's numbers are printed round, and its answer is worked from them as printed.


def _bar_entry(rng: np.random.Generator) -> Question:
    area, length = pick(rng, (100.0, 200.0, 500.0)), pick(rng, (0.5, 1.0, 2.0))
    angle = pick(rng, (30.0, 45.0, 60.0))
    a = math.radians(angle)
    frame = Frame(
        (Node(0.0, 0.0, Support.PINNED), Node(length * math.cos(a), length * math.sin(a))),
        (Element(Kind.BAR, 0, 1, section=Section(depth=math.sqrt(area) / 1000, width=math.sqrt(area) / 1000)),),
    )
    part = assemble(frame).locals[0]
    k = float(part.stiffness()[2, 2]) / 1e6  # u2's diagonal
    return Question(
        f"A steel bar (E = 210 GPa) of section {sig(area, 6)} mm² and length {sig(length, 6)} m runs from node 1 up at "
        f"{sig(angle, 6)}° to x. What does it add to K at row and column u<sub>2</sub>, in MN/m?",
        k,
        f"Its own k' is (EA/L)[[1, −1], [−1, 1]] on the stretch, EA/L = {number(210e9 * area * 1e-6 / length / 1e6)} "
        f"MN/m, and T takes u<sub>2</sub> into it as cos γ. So Tᵀk′T has (EA/L) cos²γ there: "
        f"{number(k)} MN/m.",
        unit="MN/m",
        setup=dict(frame=frame, picked=0, tab=TAB_ASSEMBLY),
    )


def _truss_dofs(rng: np.random.Generator) -> Question:
    bays = int(pick(rng, (2, 3, 4, 5, 6)))
    frame = warren(bays)
    free = int(assemble(frame).free.sum())
    joints = len(frame.nodes)
    return Question(
        f"A Warren truss of {bays} bays (bars only: {bays + 1} joints along the bottom, {bays} along the top) is "
        "pinned at one end and on a roller at the other. How many free DOFs has it?",
        free,
        f"Each of the {joints} joints has u, v and θ, but bars don't turn the joints: the {joints} θ's are unused. "
        f"The pin holds two DOFs and the roller one: 2 × {joints} − 3 = {free}.",
        setup=dict(frame=frame, grid=0.1),
    )


def _tip_mass(rng: np.random.Generator) -> Question:
    side, length = pick(rng, (10.0, 15.0, 20.0)), pick(rng, (0.5, 0.8, 1.0))
    mass = pick(rng, (5.0, 10.0, 20.0))
    I = (side / 1000) ** 4 / 12
    k = 3 * 210e9 * I / length**3
    f = math.sqrt(k / mass) / TWO_PI
    sec = Section(depth=side / 1000, width=side / 1000)
    frame = cantilever(length, 4, sec)
    frame = frame.with_element(Element(Kind.MASS, len(frame.nodes) - 1, value=mass))
    return Question(
        f"A steel cantilever (E = 210 GPa), {sig(side, 6)} × {sig(side, 6)} mm and {sig(length, 6)} m long, carries a {sig(mass, 6)} kg mass "
        "at its tip, much heavier than the beam. About what frequency does it bounce at, the beam's own mass "
        "left out?",
        f,
        f"The tip's stiffness is 3EI/L³, I = s⁴/12 = {number(I * 1e12)} mm⁴: k = {number(k)} N/m, and "
        f"f = √(k/m)/2π = {number(f)} Hz. (The page's model counts the beam's mass too, so it comes out a little "
        "lower.)",
        unit="Hz",
        setup=dict(frame=frame, grid=0.1),
    )


def _square(rng: np.random.Generator) -> Question:
    return Question(
        "Four bars make a square, its bottom two corners pinned, and a fifth runs across it from one pinned corner "
        "to the opposite top one. How many of its modes are at 0 Hz?",
        0,
        "None: the fold into a parallelogram would stretch the diagonal, so four working bars (the two sides, the "
        "top and the diagonal) hold the top joints' four DOFs; its first mode is at 277 Hz. Maxwell's count has one "
        "to spare (8 against 5 + 4): the bottom bar between two pins still does nothing.",
        choices=("None", "One", "Two", "Four"),
        why=(
            "",
            "That's the square without its diagonal, folding into a parallelogram; with it, the fold would stretch "
            "the diagonal, so it's held.",
            "Four working bars, the two sides, the top and the diagonal, hold the top joints' four DOFs: none is "
            "left free.",
            "Four is the top joints with no bars at all; each working bar holds one of their DOFs, and there are four.",
        ),
        setup=dict(frame=SQUARE.with_element(Element(Kind.BAR, 0, 2))),
        predict=True,
    )


def _lumped(rng: np.random.Generator) -> Question:
    return Question(
        "A beam model's mass is switched from consistent to lumped (half each element's at each end). What "
        "happens to its frequencies?",
        0,
        "They fall: the consistent mass makes the mesh a Rayleigh–Ritz model, whose frequencies are upper bounds; "
        "lumped puts the mass at the nodes, where it moves most, and the turns get none. For a cantilever in four "
        "beams: 41.78 → 40.61 Hz, 262.1 → 238.7, 738.7 → 632.1.",
        choices=("They fall", "They rise", "They don't change", "Only the axial modes change"),
        why=(
            "",
            "Consistent masses make the mesh a Rayleigh–Ritz model, whose frequencies are upper bounds; lumped "
            "masses at the nodes come out below them.",
            "The mass matrix sets the frequencies as much as the stiffness does: lumping it moves them, by several "
            "percent at the higher modes.",
            "The bending modes change most: lumping gives the sections' turning no inertia and puts each element's "
            "mass at its ends.",
        ),
        setup=dict(frame=dataclasses.replace(cantilever(1.0, 4), lumped=True), matrix=Matrix.M, grid=0.125),
        predict=True,
    )


def _pinned_bases(rng: np.random.Generator) -> Question:
    return Question(
        "A portal frame's two column bases are clamped. They're changed to pins. What happens to its sway mode?",
        0,
        "Its frequency drops to about half (14.90 → 6.78 Hz for the Things to try one): pinned at the foot, each "
        "column bends in single curvature, like a cantilever held by the girder at the top, instead of double. "
        "A cantilever's tip is 4 times as soft as a column clamped at both ends, so f falls by about √4 = 2.",
        choices=(
            "It falls to about half",
            "It rises",
            "It hardly changes",
            "It falls to 0 Hz: a mechanism",
        ),
        why=(
            "",
            "Pins free the columns' feet to turn, which can only make the frame softer.",
            "Pinned at the foot, each column bends in single curvature, like a cantilever, instead of double: 4 "
            "times as soft, half the frequency.",
            "The girder still holds the columns' tops, so the frame still resists sway: softer, not a mechanism.",
        ),
        setup=dict(frame=portal(2.0, 1.5, 4, base=Support.PINNED)),
        predict=True,
    )


def _timoshenko(rng: np.random.Generator) -> Question:
    return Question(
        "A deep beam (its length 5 times its depth) is switched from Euler–Bernoulli to Timoshenko beams. What "
        "happens to its bending frequencies?",
        0,
        "They fall, the higher modes most: shear adds to the bending's deflection, and the sections' turning adds "
        "inertia, both more as the half waves shorten toward the depth (−6 %, −18 % and −29 % for the first three "
        "here).",
        choices=(
            "They fall, the higher modes most",
            "They fall, all by the same fraction",
            "They rise, the higher modes most",
            "They don't change",
        ),
        why=(
            "",
            "Shear and rotary inertia matter more as the half waves shorten toward the depth, so the higher modes "
            "fall most.",
            "Shear flexibility and rotary inertia both lower a frequency, and Timoshenko's beam adds both.",
            "At five depths long, shear and the sections' turning matter: −6 % for mode 1, more above.",
        ),
        setup=dict(frame=dataclasses.replace(simply_supported(1.0, 8, DEEP), theory=Theory.TIMOSHENKO), grid=0.125),
        predict=True,
    )


def _one_element(rng: np.random.Generator) -> Question:
    return Question(
        "A cantilever is modeled as one beam element. Its first mode comes out 0.5 % above Euler's exact value. "
        "About how far off is its second?",
        0,
        "About 58 % high (413.6 Hz against 261.8 for a 1 m, 50 × 50 mm steel beam): one element's two cubics "
        "can't bend into the second mode's shape, with its node along the beam. Divide the beam (Into, on the left) "
        "and the frequencies come down onto Euler's, from above: a consistent-mass mesh is a Rayleigh–Ritz model.",
        choices=(
            "About 58 % high",
            "About 0.5 % high, like the first",
            "A little low",
            "About 5 % high",
        ),
        why=(
            "",
            "The first mode's shape is close to a cubic, so one element gets it; the second has a node along the "
            "beam, which one element's cubics can't make.",
            "A consistent-mass mesh is a Rayleigh–Ritz model: its frequencies can only be too high.",
            "Far worse than that: the second mode's shape is beyond one element's cubics, so it comes out 58 % high.",
        ),
        setup=dict(frame=cantilever(1.0, 1), picked=0),
        predict=True,
    )


def _brace_spec(rng: np.random.Generator) -> Question:
    span, height = pick(rng, (2.0, 3.0)), pick(rng, (1.5, 2.0))
    start = portal(span, height, 2, base=Support.PINNED)
    f0 = float(modes(start).hz[0])
    target = 3 * float(number(f0))

    def goal(t: FrameState):
        try:
            f1 = float(modes(t.frame).hz[0])
        except FrameError:
            f1 = 0.0
        same = t.frame.nodes[: len(start.nodes)] == start.nodes
        return (
            Requirement("The nodes and their supports kept", "kept" if same else "changed", same),
            at_least("The first frequency", f1, target, "Hz"),
        )

    braced = start.with_element(Element(Kind.BAR, 0, 4))  # a base to the far top corner (2 members a side)
    return Question(
        f"This portal frame ({sig(span, 6)} m wide, {sig(height, 6)} m high, 50 × 50 mm steel) stands on pins and sways at "
        f"{number(f0)} Hz. Without moving its nodes or changing its supports, raise its first frequency to at "
        f"least {number(target)} Hz.",
        0,
        "Brace it: a bar across the diagonal (the Bar tool, from a base to the opposite top corner) stops the "
        "sway, which only bent the columns, by stretching instead. The first mode is then the girder's bending, "
        f"{number(float(modes(braced).hz[0]))} Hz. Thicker columns would do it too, but slowly: f grows only as "
        "the depth to the 1.5.",
        setup=dict(frame=start),
        goal=goal,
        design=dict(frame=braced),
    )


def _rayleigh(rng: np.random.Generator) -> Question:
    f1 = pick(rng, (2.0, 5.0, 10.0, 20.0))
    f2 = f1 * pick(rng, (2.5, 3.0, 4.0))
    f3 = f2 * pick(rng, (3.0, 5.0, 10.0))
    zeta = pick(rng, (0.01, 0.02, 0.05))
    alpha, beta = rayleigh(zeta, np.array([f1, f2]))
    w3 = TWO_PI * f3
    z3 = 0.5 * (alpha / w3 + beta * w3)
    return Question(
        f"A frame's Rayleigh damping C = αM + βK is set to ζ = {sig(100 * zeta, 6)} % at its first two modes, {sig(f1, 6)} and "
        f"{sig(f2, 6)} Hz. What is ζ at a mode at {sig(f3, 6)} Hz, in %?",
        100 * z3,
        f"ζ = (α/ω + βω)/2, and α = 2ζω₁ω₂/(ω₁ + ω₂) = {number(alpha)} 1/s, β = 2ζ/(ω₁ + ω₂) = {number(beta)} s "
        f"meet it at both. At ω = 2π × {sig(f3, 6)}: ζ = {number(100 * z3)} %. Above mode 2 the βω term grows "
        "without end: Rayleigh damping kills high modes.",
        unit="%",
    )


def _step(rng: np.random.Generator) -> Question:
    force, length = pick(rng, (200.0, 500.0, 1000.0)), pick(rng, (0.5, 0.8, 1.0))
    side = pick(rng, (30.0, 40.0, 50.0))
    I = (side / 1000) ** 4 / 12
    static = force * length**3 / (3 * 210e9 * I)
    sec = Section(depth=side / 1000, width=side / 1000)
    frame = cantilever(length, 4, sec)
    return Question(
        f"An undamped steel cantilever (E = 210 GPa), {sig(side, 6)} × {sig(side, 6)} mm and {sig(length, 6)} m long, has a "
        f"{sig(force, 6)} N force put on its tip at once, and left there. How far does the tip go at most, in mm?",
        2000 * static,
        f"Twice the static deflection FL³/3EI = {number(1000 * static)} mm (I = s⁴/12 = {number(I * 1e12)} mm⁴): "
        f"{number(2000 * static)} mm. A suddenly applied load does as much work on the way as the spring stores "
        "when it stops, F x = ½ k x², so x = 2F/k; the frame's other modes change it by a fraction of a percent.",
        unit="mm",
        setup=dict(frame=frame, grid=0.125),
    )


def _damper_spec(rng: np.random.Generator) -> Question:
    target = pick(rng, (8.0, 10.0, 12.0))
    start = storeys()

    def goal(t: FrameState):
        try:
            first = formulations(t.frame).modes[0]
        except FrameError:
            first = None
        zeta = 100 * first.zeta_exact if first is not None and first.pole is not None else 0.0
        zeta = 0.0 if abs(zeta) < 1e-6 else zeta  # an undamped mode's is round-off, not −10⁻¹³ %
        mpc = first.measures.mpc if first is not None and first.measures is not None else 0.0
        same = t.frame.nodes[: len(start.nodes)] == start.nodes
        return (
            Requirement("The nodes and their supports kept", "kept" if same else "changed", same),
            kept("Rayleigh damping ζ", 100 * t.frame.zeta, 0.0, "%"),
            at_least("Mode 1's ζ (the state space's)", zeta, target, "%"),
            at_least("Mode 1's MPC", mpc, 0.95),
        )

    damped = start.with_element(Element(Kind.DAMPER, 6, None, value=1000.0, anchor=(-0.5, 2.0)))
    return Question(
        f"Damp this two-story frame's first mode to ζ ≥ {sig(target, 6)} % with dampers (Rayleigh damping left at 0), "
        "without moving its nodes, and keep the mode nearly real: MPC ≥ 0.95.",
        0,
        "Put a damper where the mode moves most: the top floor sways furthest in mode 1, so 1000 N·s/m from it "
        f"to the ground gives ζ = {number(100 * formulations(damped).modes[0].zeta_exact)} % with MPC 0.992. On "
        "the first floor it takes twice that, and the mode goes more complex (2000 N·s/m: 9.61 %, MPC 0.969).",
        setup=dict(frame=start, tab=TAB_FORMULATIONS),
        goal=goal,
        design=dict(frame=damped, tab=TAB_FORMULATIONS),
    )


PROBLEMS = tuple(
    Problem(key, title, "frame_page", f"See {page_link('frame_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("bar-entry", "A bar's share of K", "transformation", "From the element's axes to the frame's", _bar_entry),
        ("one-element", "Predict: one beam element", "modes", "The modes", _one_element),
        ("truss-dofs", "A truss's free DOFs", "constraints", "Supports and struck-out DOFs", _truss_dofs),
        ("tip-mass", "A mass on a cantilever", "elements", "The elements' matrices", _tip_mass),
        ("square", "Predict: a square of bars", "mechanisms", "Mechanisms", _square),
        ("lumped", "Predict: lumped mass", "modes", "The modes", _lumped),
        ("pinned-bases", "Predict: pinned bases", "elements", "The elements' matrices", _pinned_bases),
        ("timoshenko", "Predict: Timoshenko beams", "timoshenko", "Timoshenko beams", _timoshenko),
        ("brace-spec", "Spec: brace a portal frame", "mechanisms", "Mechanisms", _brace_spec),
        ("rayleigh", "Rayleigh damping's ζ", "damping", "Damping", _rayleigh),
        ("step", "A step on a cantilever", "forced", "Loads and responses", _step),
        ("damper-spec", "Spec: damp a two-story frame", "complex", "Complex modes", _damper_spec),
    )
)

NOTES_HTML = load_notes("frame_builder", figures=frame_figures.FIGURES, trials=trials_html(TRIALS))
