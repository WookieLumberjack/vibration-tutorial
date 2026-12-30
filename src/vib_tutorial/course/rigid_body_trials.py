"""3D rigid body's Things to try, practice problems, tips and notes (#478 Phase 4, page standard item 7).

Its state is `view_models/rigid_body.py`'s `RigidTrial`; the app's page (`native/app/src/rigid_body_page.rs`) binds its
controls to the Rust mirror of it and runs it live. A trial is a setup to go back to: it sets the body, lets it go
spinning as it says (kicking it too, with `kicked`), and says what to look for. Its prediction is asked only once the
reader has handled the body (the app's `TrialBox`, `native/app/src/trials.rs`).

Working on it: `tests/numbers/test_numbers_rigid_body.py` checks the trials' numbers, `tests/test_practice.py` the problems.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import rotation
from ..core.practice import Prediction, Problem, Question, Requirement, at_most, kept, number, pick, rounded
from ..core.rigid_body import Body, Shape
from ..view_models.components import SHOW_L, SHOW_W
from ..view_models.rigid_body import (
    PATH_BOTH,
    TAB_AXES,
    TAB_ENERGY,
    TAB_ORIENTATION,
    Axes,
    RigidTrial,
    body_of,
)
from ..view_models.text import number as sig
from . import rigid_body_figures
from .links import load_notes, page_link
from .trials_text import trials_html

P = "rigid_body_page"

TRIALS = (
    RigidTrial(
        "Spun about the middle axis",
        "A 30 × 20 × 10 cm box spun at 6 rad/s about its middle axis (2), nudged 1° off it. The nudge grows, and "
        "the box turns over and back again and again: the intermediate-axis (tennis-racket) effect. Watch "
        "<m>ω</m>'s components in the principal axes, and <m>L</m> staying put in space.",
        spin_axis=1,
        nudge=1.0,
        predict=Prediction(
            "A 30 × 20 × 10 cm box spun about its middle axis, nudged 1° off it. What does it do?",
            ("It keeps spinning about that axis, wobbling a little", "It turns over and back, again and again"),
            1,
            why=(
                "Spin about the least or the greatest axis is stable, but this is the middle one: a nudge grows "
                "(the tennis-racket effect).",
                "",
            ),
        ),
    ),
    RigidTrial(
        "Spun about the greatest axis",
        "The same box spun about its greatest axis (3), nudged 5° off it: the nudge only circles, and the box "
        "wobbles but never turns over. Its <m>ω</m> traces a closed loop round axis 3 on the body (Poinsot's "
        "polhode, drawn turning with it). Try axis 1 too.",
        spin_axis=2,
        nudge=5.0,
        path=PATH_BOTH,
        predict=Prediction(
            "The same box spun about its greatest axis, nudged 5° off it. What does it do?",
            ("It keeps spinning about that axis, wobbling a little", "It turns over and back, again and again"),
            0,
            why=(
                "",
                "It flips only about the middle axis. About the greatest, as about the least, a nudge only circles.",
            ),
        ),
    ),
    RigidTrial(
        "ω and L point apart",
        "Spun 30° off its least axis, the box's <m>ω</m> isn't along <m>L = Iω</m>: <then><m>L</m> stays fixed in space "
        "(no torque) while <m>ω</m> wanders round it, its trail a loop about <m>L</m>.",
        spin_axis=0,
        nudge=30.0,
        show=SHOW_L,
        frame=Axes.SPACE,
    ),
    RigidTrial(
        "An off-center mass tilts the principal axes",
        "A 300 g point mass 10 cm along x and 8 cm along y: <then><m>G</m> moves toward it, and in the box's own axes the "
        "tensor gets products of inertia. On the Principal axes tab, drag the frame's arrows to turn it until the "
        "products vanish: about 18° about z, where it clicks onto the principal axes and the diagonal is the "
        "principal moments. Drag the point mass on the body and the axes turn with it.",
        point=0.3,
        point_x=0.10,
        point_y=0.08,
        spin_axis=2,
        nudge=0.0,
        tab=TAB_AXES,
        principal=True,
    ),
    RigidTrial(
        "Pull the point mass in",
        "The box spinning at 4 rad/s about z, its greatest axis, with a 500 g point mass 150 mm out along x: "
        "<m>I₃</m> = 18.33×10⁻³ kg·m². Drag the point mass in to the center as it spins: nothing outside acts, so "
        "<m>L</m> is kept, and with <m>I₃</m> down to the box's own 10.83×10⁻³ it spins at 6.77 rad/s, as a "
        "skater pulling her arms in. The energy goes up, from 0.147 J to 0.248 J: your hand's pull against the "
        "spin did the difference, and the Energy tab books it as <i>Changing the body</i>.",
        point=0.5,
        point_x=0.15,
        spin_axis=2,
        rate=4.0,
        nudge=0.0,
        tab=TAB_ENERGY,
        predict=Prediction(
            "The point mass dragged from the rim in to the center as the box spins. The spin…",
            ("slows down", "keeps its rate", "speeds up"),
            2,
            ordered=True,
            why=(
                "Nothing outside acts, so the angular momentum Iω is kept; with the mass in, I is smaller, so ω is "
                "larger.",
                "Its angular momentum Iω is kept, not its rate: I falls, so ω rises.",
                "",
            ),
        ),
    ),
    RigidTrial(
        "A kick from rest",
        "The box with a 300 g point mass at (100, 0, 50) mm, at rest, kicked 0.02 N·m·s about Z. <then><m>L</m> jumps to "
        "it and stays, but Z isn't a principal axis of this lopsided box, so <m>ω</m> isn't along <m>L</m> (about "
        "4° off) and it wobbles as it spins up to about 1.56 rad/s. The kick's work is all the energy it has. "
        "Kick it again, about another axis or the body's own, as it turns.",
        point=0.3,
        point_x=0.10,
        point_z=0.05,
        rate=0.0,
        nudge=0.0,
        kick_axis=2,
        kick_size=0.02,
        kicked=True,
        show=SHOW_L,
        frame=Axes.SPACE,
    ),
    RigidTrial(
        "Euler's rates blow up at the lock",
        "The box turning steadily at 2 rad/s about its x, which carries its z within 1.7° of Z, at 0.1× speed. <then>Its "
        "<m>ω</m> is steady, but <m>φ̇</m> = (<m>ω₁</m> sin <m>ψ</m> + <m>ω₂</m> cos <m>ψ</m>)/sin <m>θ</m> climbs "
        "to about 67 rad/s, 33 times <m>ω</m>, as <m>θ</m> passes its least, and <m>φ</m> and <m>ψ</m> swing "
        "through half a turn in a moment; through Z itself they'd be unbounded: gimbal lock, where <m>φ</m> and "
        "<m>ψ</m> turn about the same axis and only their sum counts. The quaternion's rates, "
        "<m>½q ⊗ ω</m>, stay as steady as <m>ω</m>.",
        spin_axis=0,
        rate=2.0,
        nudge=0.0,
        pose_theta=20.0,
        pose_psi=175.0,
        speed=0.1,
        tab=TAB_ORIENTATION,
    ),
    RigidTrial(
        "Step it three ways",
        "The box tipped 50° and spun 20° off its least axis, stepped torque-free at a coarse 1/20 of a turn as a "
        "rotation matrix, as Euler angles and as a quaternion, for 10 s (the Orientation tab's last part). <then>The "
        "quaternion ends about 0.05° off, the matrix about 0.3° and no longer quite a rotation, and the Euler "
        "angles about 13°: the nearer they pass to the lock, the worse they step. Then try the rates trial's "
        "start, which passes it within 1.7°.",
        spin_axis=0,
        nudge=20.0,
        pose_phi=30.0,
        pose_theta=50.0,
        pose_psi=20.0,
        tab=TAB_ORIENTATION,
    ),
)

SIDES = (100.0, 150.0, 200.0, 250.0, 300.0, 400.0)  # mm, a problem's box's


def _box(rng: np.random.Generator) -> tuple[float, float, float, float]:
    """A problem's box: its mass (kg) and three different sides (mm), largest first."""
    a, b, c = sorted(rng.choice(SIDES, 3, replace=False), reverse=True)
    return pick(rng, (0.5, 1.0, 2.0, 4.0)), float(a), float(b), float(c)


def _box_moment(rng: np.random.Generator) -> Question:
    m, a, b, c = _box(rng)
    k = int(rng.integers(3))
    axis = "xyz"[k]
    others = [s for j, s in enumerate((a, b, c)) if j != k]
    body = Body(Shape.CUBOID, m, a / 1000, b / 1000, c / 1000)
    answer = float(body.inertia()[k, k])
    return Question(
        f"A uniform {sig(m, 6)} kg box, {sig(a, 6)} × {sig(b, 6)} × {sig(c, 6)} mm along its x, y, z. What is its moment of inertia about "
        f"its {axis} axis, through its center?",
        answer,
        f"I<sub>{axis}{axis}</sub> = m(s₁² + s₂²)/12 with the two sides across that axis: {sig(m, 6)} × ({sig(others[0] / 1000, 6)}² + "
        f"{sig(others[1] / 1000, 6)}²)/12 = {number(answer)} kg·m².",
        unit="kg·m²",
        setup=dict(mass=m, a=a / 1000, b=b / 1000, c=c / 1000, rate=0.0, nudge=0.0, tab=TAB_AXES),
    )


def _point_centre(rng: np.random.Generator) -> Question:
    m, a, b, c = _box(rng)
    mp = pick(rng, (0.1, 0.2, 0.5, 1.0))
    x = pick(rng, (50.0, 80.0, 100.0, 120.0))
    G = Body(Shape.CUBOID, m, a / 1000, b / 1000, c / 1000, mp, (x / 1000, 0.0, 0.0)).centre()[0] * 1000
    return Question(
        f"A {sig(m, 6)} kg box carries a {sig(mp, 6)} kg point mass {sig(x, 6)} mm along x from its center. How far from the box's "
        "center is the center of mass G?",
        G,
        f"G is the masses' average place: {sig(mp, 6)} × {sig(x, 6)}/({sig(m, 6)} + {sig(mp, 6)}) = {number(G)} mm along x.",
        unit="mm",
        setup=dict(
            mass=m,
            a=a / 1000,
            b=b / 1000,
            c=c / 1000,
            point=mp,
            point_x=x / 1000,
            rate=0.0,
            nudge=0.0,
            tab=TAB_AXES,
        ),
    )


def _point_product(rng: np.random.Generator) -> Question:
    m, a, b, c = _box(rng)
    mp = pick(rng, (0.1, 0.2, 0.3, 0.5))
    x, y = pick(rng, (50.0, 80.0, 100.0)), pick(rng, (40.0, 60.0, 80.0))
    body = Body(Shape.CUBOID, m, a / 1000, b / 1000, c / 1000, mp, (x / 1000, y / 1000, 0.0))
    answer = float(body.inertia()[0, 1]) * 1e4  # kg·cm²: a few, where kg·m² would be 10⁻⁴
    reduced = m * mp / (m + mp)
    return Question(
        f"A {sig(m, 6)} kg box carries a {sig(mp, 6)} kg point mass at ({sig(x, 6)}, {sig(y, 6)}, 0) mm from its center. How big is the "
        "product of inertia I<sub>xy</sub> about the center of mass, in the box's axes, in kg·cm²? (It is "
        "negative: give its size.)",
        -answer,
        f"I<sub>xy</sub> = −Σmxy about G. The box alone has none; moved to G and with the point mass it comes to "
        f"−(m m<sub>p</sub>/(m + m<sub>p</sub>))xy = −{number(reduced)} × {sig(x / 10, 6)} × {sig(y / 10, 6)} = "
        f"{number(answer)} kg·cm² (lengths in cm), of size {number(-answer)}.",
        unit="kg·cm²",
        setup=dict(
            mass=m,
            a=a / 1000,
            b=b / 1000,
            c=c / 1000,
            point=mp,
            point_x=x / 1000,
            point_y=y / 1000,
            rate=0.0,
            nudge=0.0,
            tab=TAB_AXES,
        ),
    )


def _flip_predict(rng: np.random.Generator) -> Question:
    m, a, b, c = _box(rng)
    k = int(rng.integers(3))  # principal axis k: the longest side's (least I), the middle's, the shortest's
    side = ("longest", "middle", "shortest")[k]
    flips, keeps = "It turns over and back, again and again", "It keeps spinning about that axis, wobbling a little"
    return Question(
        f"A box {sig(a, 6)} × {sig(b, 6)} × {sig(c, 6)} mm, free in space, is spun about the axis along its {side} side, a little off "
        "it. What does it do?",
        0,
        f"The moment about an axis is m(s₁² + s₂²)/12 over the two sides across it, so the {side} side's axis has the "
        + ("least" if k == 0 else "middle" if k == 1 else "greatest")
        + " moment. "
        + (
            "Spin about the middle axis is unstable: a nudge grows, and it flips (the tennis-racket effect)."
            if k == 1
            else "Spin about the least or the greatest is stable: a nudge only circles."
        ),
        choices=(flips, keeps) if k == 1 else (keeps, flips),
        why=(
            "",
            (
                "Spin about the least or the greatest axis is stable, but this is the middle one: a nudge grows "
                "(the tennis-racket effect)."
                if k == 1
                else f"It flips only about the middle axis; the {side} side's has the "
                + ("least" if k == 0 else "greatest")
                + " moment, where a nudge only circles."
            ),
        ),
        setup=dict(mass=m, a=a / 1000, b=b / 1000, c=c / 1000, spin_axis=k, rate=6.0, nudge=2.0, show=SHOW_W),
        predict=True,
    )


def _flip_rate(rng: np.random.Generator) -> Question:
    m, a, b, c = _box(rng)
    rate = pick(rng, (2.0, 4.0, 6.0, 10.0))
    I1, I2, I3 = (rounded(v, 4) for v in Body(Shape.CUBOID, m, a / 1000, b / 1000, c / 1000).principal()[0])
    lam = rate * math.sqrt((I2 - I1) * (I3 - I2) / (I1 * I3))
    return Question(
        f"A box with principal moments {number(I1 * 1e3, 4)}, {number(I2 * 1e3, 4)} and {number(I3 * 1e3, 4)} "
        f"×10⁻³ kg·m² is spun at {sig(rate, 6)} rad/s about its middle axis. At what rate λ does a small nudge grow?",
        lam,
        f"λ = ω₀√((I₂ − I₁)(I₃ − I₂)/(I₁I₃)) = {sig(rate, 6)} × √(({number(I2 * 1e3, 4)} − {number(I1 * 1e3, 4)})"
        f"({number(I3 * 1e3, 4)} − {number(I2 * 1e3, 4)})/({number(I1 * 1e3, 4)} × {number(I3 * 1e3, 4)})) = "
        f"{number(lam)} /s: it grows e-fold every {number(1 / lam)} s.",
        unit="1/s",
        setup=dict(mass=m, a=a / 1000, b=b / 1000, c=c / 1000, spin_axis=1, rate=rate, nudge=1.0, show=SHOW_W),
    )


def _euler_rate(rng: np.random.Generator) -> Question:
    theta = pick(rng, (2.0, 5.0, 10.0, 30.0, 60.0))
    psi = pick(rng, (0.0, 30.0, 45.0, 90.0))
    w1, w2 = pick(rng, (0.5, 1.0, 2.0)), pick(rng, (0.5, 1.0, 3.0))  # both > 0: φ̇ > 0
    answer = rotation.euler_rates(math.radians(theta), math.radians(psi), np.array([w1, w2, 0.0]))[0]
    return Question(
        f"A body's Euler angles (z-x-z) are θ = {sig(theta, 6)}° and ψ = {sig(psi, 6)}°, and it turns at ω₁ = {sig(w1, 6)}, ω₂ = "
        f"{sig(w2, 6)} rad/s in its own axes. How fast is φ changing?",
        answer,
        f"φ̇ = (ω₁ sin ψ + ω₂ cos ψ)/sin θ = ({sig(w1, 6)} sin {sig(psi, 6)}° + {sig(w2, 6)} cos {sig(psi, 6)}°)/sin {sig(theta, 6)}° = "
        f"{number(answer)} rad/s" + (": the smaller θ, the faster, whatever ω does." if theta <= 5 else "."),
        unit="rad/s",
    )


def _quaternion_angle(rng: np.random.Generator) -> Question:
    q0 = pick(rng, (0.966, 0.866, 0.707, 0.5, 0.259))
    answer = math.degrees(2.0 * math.acos(q0))
    return Question(
        f"An orientation's unit quaternion has q₀ = {sig(q0, 6)}. Through what angle χ does it turn the body, about its "
        "axis?",
        answer,
        f"q₀ = cos(χ/2), so χ = 2 cos⁻¹ {sig(q0, 6)} = {number(answer)}°. The other three components are sin(χ/2) times "
        "the axis.",
        unit="°",
    )


def _cylinder_length(rng: np.random.Generator) -> Question:
    r = pick(rng, (20.0, 30.0, 50.0, 80.0))
    m = pick(rng, (0.5, 1.0, 2.0))
    length = math.sqrt(3.0) * r
    return Question(
        f"A uniform {sig(m, 6)} kg cylinder is {sig(r, 6)} mm in radius. How long must it be for its moment across (about a "
        "diameter, through its center) to equal its moment along its axis, in mm?",
        length,
        f"Across, m(3r² + L²)/12; along, ½mr². Equal when 3r² + L² = 6r², L = √3 r = 1.732 × {sig(r, 6)} = "
        f"{number(length)} mm. Then every axis through G is principal, as for a sphere: no axis is the middle one.",
        unit="mm",
        setup=dict(shape=Shape.CYLINDER, mass=m, a=r / 1000, c=round(length) / 1000, rate=0.0, nudge=0.0, tab=TAB_AXES),
    )


def _momentum_angle(rng: np.random.Generator) -> Question:
    m, a, b, c = _box(rng)
    I1, I2, _ = (rounded(v, 3) for v in Body(Shape.CUBOID, m, a / 1000, b / 1000, c / 1000).principal()[0])
    w1, w2 = pick(rng, (1.0, 2.0, 3.0)), pick(rng, (1.0, 2.0, 3.0))
    L1, L2 = I1 * w1, I2 * w2
    angle = math.degrees(math.atan2(L2, L1) - math.atan2(w2, w1))
    return Question(
        f"A box with principal moments I₁ = {number(I1 * 1e3, 3)} and I₂ = {number(I2 * 1e3, 3)} ×10⁻³ kg·m² turns "
        f"at ω = ({sig(w1, 6)}, {sig(w2, 6)}, 0) rad/s in its principal axes. By how many degrees does its angular momentum L "
        "lean away from ω?",
        abs(angle),
        f"L = Iω = (I₁ω₁, I₂ω₂, 0) = ({number(L1 * 1e3, 3)}, {number(L2 * 1e3, 3)}, 0) ×10⁻³: at "
        f"atan({number(L2 * 1e3, 3)}/{number(L1 * 1e3, 3)}) = {number(math.degrees(math.atan2(L2, L1)))}° from "
        f"axis 1, against ω's atan({sig(w2, 6)}/{sig(w1, 6)}) = {number(math.degrees(math.atan2(w2, w1)))}°: "
        f"{number(abs(angle))}° apart. Only about a principal axis are L and ω parallel.",
        unit="°",
    )


def _flip_rate_of(t: RigidTrial) -> float:
    """How fast a nudge grows about the middle axis, for `t`'s body at its rate (1/s)."""
    I1, I2, I3 = body_of(t).principal()[0]
    return t.rate * math.sqrt(max(0.0, (I2 - I1) * (I3 - I2)) / (I1 * I3))


def _slow_flip_spec(rng: np.random.Generator) -> Question:
    rate = pick(rng, (4.0, 6.0))
    most = pick(rng, (0.5, 0.6))

    def goal(t: RigidTrial):
        return (
            Requirement("A box", t.shape.value, t.shape is Shape.CUBOID),
            Requirement("Spun about the middle axis", "yes" if t.spin_axis == 1 else "no", t.spin_axis == 1),
            kept("The rate", t.rate, rate, "rad/s"),
            Requirement("No point mass", f"{sig(t.point, 6)} kg", t.point == 0.0),
            at_most("The nudge's growth rate λ", _flip_rate_of(t), most, "1/s"),
        )

    return Question(
        f"The box spins at {sig(rate, 6)} rad/s about its middle axis, and a nudge flips it. Change its sides (no point "
        f"mass, the same rate) until a nudge grows no faster than λ = {sig(most, 6)} /s.",
        0,
        "λ = ω₀√((I₂ − I₁)(I₃ − I₂)/(I₁I₃)) is small when the middle moment nearly equals one of the others: make "
        "two sides nearly equal. 300 × 200 × 198 mm gives λ = 0.373 /s at 6 rad/s; with two sides equal the body is "
        "symmetric and its spin about the odd axis is steady.",
        setup=dict(rate=rate, nudge=1.0, spin_axis=1, show=SHOW_W),
        goal=goal,
        design=dict(rate=rate, nudge=1.0, spin_axis=1, c=0.198, show=SHOW_W),
    )


PROBLEMS = tuple(
    Problem(key, title, "rigid_body_page", f"See {page_link('rigid_body_page', anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("box-moment", "A box's moment of inertia", "inertia-tensor", "The inertia tensor", _box_moment),
        ("point-centre", "A point mass moves G", "inertia-tensor", "The inertia tensor", _point_centre),
        ("point-product", "A product of inertia", "inertia-tensor", "The inertia tensor", _point_product),
        ("flip-predict", "Predict: does it flip?", "intermediate-axis", "The intermediate axis", _flip_predict),
        ("flip-rate", "How fast a nudge grows", "intermediate-axis", "The intermediate axis", _flip_rate),
        ("euler-rate", "Euler's rates", "orientation", "Writing down how it's turned", _euler_rate),
        ("quaternion-angle", "A quaternion's turn", "orientation", "Writing down how it's turned", _quaternion_angle),
        ("cylinder-length", "A cylinder with no middle axis", "principal-axes", "Principal axes", _cylinder_length),
        ("momentum-angle", "L leans away from ω", "inertia-tensor", "The inertia tensor", _momentum_angle),
        ("slow-flip-spec", "Spec: a slow flip", "intermediate-axis", "The intermediate axis", _slow_flip_spec),
    )
)

PROBLEMS = tuple(
    Problem(key, title, P, f"See {page_link(P, anchor, section)}.", make)
    for key, title, anchor, section, make in (
        ("box-moment", "A box's moment of inertia", "inertia-tensor", "The inertia tensor", _box_moment),
        ("point-centre", "A point mass moves G", "inertia-tensor", "The inertia tensor", _point_centre),
        ("point-product", "A product of inertia", "inertia-tensor", "The inertia tensor", _point_product),
        ("flip-predict", "Predict: does it flip?", "intermediate-axis", "The intermediate axis", _flip_predict),
        ("flip-rate", "How fast a nudge grows", "intermediate-axis", "The intermediate axis", _flip_rate),
        ("euler-rate", "Euler's rates", "orientation", "Writing down how it's turned", _euler_rate),
        ("quaternion-angle", "A quaternion's turn", "orientation", "Writing down how it's turned", _quaternion_angle),
        ("cylinder-length", "A cylinder with no middle axis", "principal-axes", "Principal axes", _cylinder_length),
        ("momentum-angle", "L leans away from ω", "inertia-tensor", "The inertia tensor", _momentum_angle),
        ("slow-flip-spec", "Spec: a slow flip", "intermediate-axis", "The intermediate axis", _slow_flip_spec),
    )
)

TIPS = {
    "shape": "<p>A uniform box (sides a, b, c along its x, y, z), a cylinder (radius a, length c along z) or a "
    "sphere (radius a).</p>",
    "mass": "<p>The shape's mass, spread evenly through it. Changed as it turns, L is kept.</p>",
    "a": "<p>A box's side along x; a cylinder's or a sphere's radius. Or drag the ring on its +x face.</p>",
    "b": "<p>A box's side along y.</p>",
    "c": "<p>A box's side along z; a cylinder's length.</p>",
    "point": "<p>A point mass fixed to the body: 0 for none. Off the body's axes it adds products of inertia and "
    "tilts the principal axes. Drag its dot on the body to move it as it turns.</p>",
    "offset": "<p>Where the point mass sits from the shape's center, along the body's x, y, z.</p>",
    "spin_axis": "<p>Which principal axis it spins about when let go: 1 has the least moment, 3 the greatest.</p>",
    "rate": "<p>How fast it spins when let go, rad/s.</p>",
    "nudge": "<p>How far ω starts off the axis, toward the next principal axis. 0 spins exactly about it.</p>",
    "kick_axis": "<p>The axis the Kick turns it about: one of space's (a push that keeps its direction) or one "
    "of the body's own (a thruster fixed to it).</p>",
    "kick_size": "<p>The kick's impulse, N·m·s: L jumps by this, over 50 ms.</p>",
    "kick": "<p>Kick it now, as it turns. Or drag across the body itself: it's flicked the way you drag.</p>",
    "comp_show": "<p>What to plot as it runs: ω, L = Iω (about G), the torque τ, or the six numbers of the "
    "inertia tensor I.</p>",
    "comp_frame": "<p>Whose axes the components are in. <b>Space</b>: fixed. <b>Body</b>: the shape's own x, y, "
    "z, turning with it. <b>Principal</b>: the body's principal axes, turning with it too, in which I is "
    "diagonal.</p>",
    "comp_span": "<p>How much of the run to plot.</p>",
    "path": "<p>Where the view traces ω's direction. <b>In space</b>: where it has pointed, the last few seconds. "
    "<b>On the body</b>: where it has pointed in the body's own axes, drawn turning with it: torque-free, a closed "
    "loop round the axis it spins about (Poinsot's polhode), or, spun about the middle axis, a path from that "
    "axis's one end to the other.</p>",
    "vectors": "<p>Draw L, ω and a kick's τ from G, each scaled to fit.</p>",
    "principal": "<p>Draw the body's principal axes 1, 2, 3 (dashed).</p>",
    "drift_step": "<p>The step the three are stepped with, as a fraction of a turn at the body's starting rate: a "
    "coarse step, so the drift shows within the run.</p>",
    "drift_span": "<p>How long to step them for.</p>",
    "pose": "<p>How the body is turned when let go, as Euler's z-x-z angles: φ about Z, then θ about the line of "
    "nodes (where x has got to), then ψ about the body's own z. B = R<sub>z</sub>(φ) R<sub>x</sub>(θ) "
    "R<sub>z</sub>(ψ).</p>",
}

NOTES_HTML = load_notes("rigid_body", figures=rigid_body_figures.FIGURES, trials=trials_html(TRIALS))

__all__ = ["NOTES_HTML", "PROBLEMS", "TIPS", "TRIALS"]
