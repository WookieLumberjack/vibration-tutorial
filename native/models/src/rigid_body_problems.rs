//! 3D rigid body's practice problems, as `course/rigid_body_trials.py`'s `PROBLEMS`: each question's numbers printed
//! round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/rigid_body_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/rigid_body_page.json`).

use crate::components::SHOW_W;
use crate::practice::{Draw, Problem, Question, Requirement, at_most, kept, number, pick, rounded};
use crate::rigid_body::{Body, Shape};
use crate::rigid_body_trials::{RigidTrial, TAB_AXES, body_of};
use crate::rotation;
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<RigidTrial>; 10] = [
    Problem {
        key: "box-moment",
        make: box_moment,
    },
    Problem {
        key: "point-centre",
        make: point_centre,
    },
    Problem {
        key: "point-product",
        make: point_product,
    },
    Problem {
        key: "flip-predict",
        make: flip_predict,
    },
    Problem {
        key: "flip-rate",
        make: flip_rate,
    },
    Problem {
        key: "euler-rate",
        make: euler_rate,
    },
    Problem {
        key: "quaternion-angle",
        make: quaternion_angle,
    },
    Problem {
        key: "cylinder-length",
        make: cylinder_length,
    },
    Problem {
        key: "momentum-angle",
        make: momentum_angle,
    },
    Problem {
        key: "slow-flip-spec",
        make: slow_flip_spec,
    },
];

const SIDES: [f64; 6] = [100.0, 150.0, 200.0, 250.0, 300.0, 400.0]; // mm, a problem's box's

/// The view's `number(x, 6)`: the inputs as drawn.
fn sig(x: f64) -> String {
    text::number(x, 6)
}

/// The practice module's `number(x)`: 3 figures.
fn n3(x: f64) -> String {
    number(x, 3)
}

/// A problem's box: its mass (kg) and three different sides (mm), largest first.
fn draw_box(rng: &mut dyn Draw) -> (f64, f64, f64, f64) {
    let mut sides: Vec<f64> = rng.choose(SIDES.len(), 3).iter().map(|&i| SIDES[i]).collect();
    sides.sort_by(|a, b| b.total_cmp(a));
    let m = pick(rng, &[0.5, 1.0, 2.0, 4.0]);
    (m, sides[0], sides[1], sides[2])
}

fn cuboid(m: f64, a: f64, b: f64, c: f64) -> Body {
    Body {
        shape: Shape::Cuboid,
        mass: m,
        a: a / 1000.0,
        b: b / 1000.0,
        c: c / 1000.0,
        ..Body::default()
    }
}

fn boxed(m: f64, a: f64, b: f64, c: f64) -> RigidTrial {
    RigidTrial {
        mass: m,
        a: a / 1000.0,
        b: b / 1000.0,
        c: c / 1000.0,
        ..RigidTrial::default()
    }
}

fn box_moment(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let (m, a, b, c) = draw_box(rng);
    let k = rng.below(3);
    let axis = ["x", "y", "z"][k];
    let others: Vec<f64> = [a, b, c]
        .iter()
        .enumerate()
        .filter(|(j, _)| *j != k)
        .map(|(_, s)| *s)
        .collect();
    let answer = cuboid(m, a, b, c).inertia()[k][k];
    Question::number(
        format!(
            "A uniform {} kg box, {} × {} × {} mm along its x, y, z. What is its moment of inertia about its {axis} \
             axis, through its center?",
            sig(m),
            sig(a),
            sig(b),
            sig(c)
        ),
        answer,
        format!(
            "I<sub>{axis}{axis}</sub> = m(s₁² + s₂²)/12 with the two sides across that axis: {} × ({}² + {}²)/12 = {} \
             kg·m².",
            sig(m),
            sig(others[0] / 1000.0),
            sig(others[1] / 1000.0),
            n3(answer)
        ),
        "kg·m²",
    )
    .setup(RigidTrial {
        rate: 0.0,
        nudge: 0.0,
        tab: TAB_AXES,
        ..boxed(m, a, b, c)
    })
}

fn point_centre(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let (m, a, b, c) = draw_box(rng);
    let mp = pick(rng, &[0.1, 0.2, 0.5, 1.0]);
    let x = pick(rng, &[50.0, 80.0, 100.0, 120.0]);
    let g = Body {
        point: mp,
        offset: [x / 1000.0, 0.0, 0.0],
        ..cuboid(m, a, b, c)
    }
    .centre()[0]
        * 1000.0;
    Question::number(
        format!(
            "A {} kg box carries a {} kg point mass {} mm along x from its center. How far from the box's center is the \
             center of mass G?",
            sig(m),
            sig(mp),
            sig(x)
        ),
        g,
        format!(
            "G is the masses' average place: {} × {}/({} + {}) = {} mm along x.",
            sig(mp),
            sig(x),
            sig(m),
            sig(mp),
            n3(g)
        ),
        "mm",
    )
    .setup(RigidTrial {
        point: mp,
        point_x: x / 1000.0,
        rate: 0.0,
        nudge: 0.0,
        tab: TAB_AXES,
        ..boxed(m, a, b, c)
    })
}

fn point_product(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let (m, a, b, c) = draw_box(rng);
    let mp = pick(rng, &[0.1, 0.2, 0.3, 0.5]);
    let x = pick(rng, &[50.0, 80.0, 100.0]);
    let y = pick(rng, &[40.0, 60.0, 80.0]);
    let body = Body {
        point: mp,
        offset: [x / 1000.0, y / 1000.0, 0.0],
        ..cuboid(m, a, b, c)
    };
    let answer = body.inertia()[0][1] * 1e4; // kg·cm²
    let reduced = m * mp / (m + mp);
    Question::number(
        format!(
            "A {} kg box carries a {} kg point mass at ({}, {}, 0) mm from its center. How big is the product of \
             inertia I<sub>xy</sub> about the center of mass, in the box's axes, in kg·cm²? (It is negative: give its \
             size.)",
            sig(m),
            sig(mp),
            sig(x),
            sig(y)
        ),
        -answer,
        format!(
            "I<sub>xy</sub> = −Σmxy about G. The box alone has none; moved to G and with the point mass it comes to \
             −(m m<sub>p</sub>/(m + m<sub>p</sub>))xy = −{} × {} × {} = {} kg·cm² (lengths in cm), of size {}.",
            n3(reduced),
            sig(x / 10.0),
            sig(y / 10.0),
            n3(answer),
            n3(-answer)
        ),
        "kg·cm²",
    )
    .setup(RigidTrial {
        point: mp,
        point_x: x / 1000.0,
        point_y: y / 1000.0,
        rate: 0.0,
        nudge: 0.0,
        tab: TAB_AXES,
        ..boxed(m, a, b, c)
    })
}

fn flip_predict(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let (m, a, b, c) = draw_box(rng);
    let k = rng.below(3);
    let side = ["longest", "middle", "shortest"][k];
    let (flips, keeps) = (
        "It turns over and back, again and again".to_string(),
        "It keeps spinning about that axis, wobbling a little".to_string(),
    );
    let moment = if k == 0 {
        "least"
    } else if k == 1 {
        "middle"
    } else {
        "greatest"
    };
    let verdict = if k == 1 {
        "Spin about the middle axis is unstable: a nudge grows, and it flips (the tennis-racket effect)."
    } else {
        "Spin about the least or the greatest is stable: a nudge only circles."
    };
    let wrong = if k == 1 {
        "Spin about the least or the greatest axis is stable, but this is the middle one: a nudge grows (the \
         tennis-racket effect)."
            .to_string()
    } else {
        format!(
            "It flips only about the middle axis; the {side} side's has the {} moment, where a nudge only circles.",
            if k == 0 { "least" } else { "greatest" }
        )
    };
    let choices = if k == 1 { [flips, keeps] } else { [keeps, flips] };
    Question::choice(
        format!(
            "A box {} × {} × {} mm, free in space, is spun about the axis along its {side} side, a little off it. What \
             does it do?",
            sig(a),
            sig(b),
            sig(c)
        ),
        0,
        format!(
            "The moment about an axis is m(s₁² + s₂²)/12 over the two sides across it, so the {side} side's axis has \
             the {moment} moment. {verdict}"
        ),
        &choices,
        &["", &wrong],
    )
    .predict(RigidTrial {
        spin_axis: k,
        rate: 6.0,
        nudge: 2.0,
        show: SHOW_W,
        ..boxed(m, a, b, c)
    })
}

fn flip_rate(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let (m, a, b, c) = draw_box(rng);
    let rate = pick(rng, &[2.0, 4.0, 6.0, 10.0]);
    let moments = cuboid(m, a, b, c).principal().0.map(|v| rounded(v, 4));
    let [i1, i2, i3] = moments;
    let lam = rate * ((i2 - i1) * (i3 - i2) / (i1 * i3)).sqrt();
    let n4 = |x: f64| number(x * 1e3, 4);
    Question::number(
        format!(
            "A box with principal moments {}, {} and {} ×10⁻³ kg·m² is spun at {} rad/s about its middle axis. At what \
             rate λ does a small nudge grow?",
            n4(i1),
            n4(i2),
            n4(i3),
            sig(rate)
        ),
        lam,
        format!(
            "λ = ω₀√((I₂ − I₁)(I₃ − I₂)/(I₁I₃)) = {} × √(({} − {})({} − {})/({} × {})) = {} /s: it grows e-fold every \
             {} s.",
            sig(rate),
            n4(i2),
            n4(i1),
            n4(i3),
            n4(i2),
            n4(i1),
            n4(i3),
            n3(lam),
            n3(1.0 / lam)
        ),
        "1/s",
    )
    .setup(RigidTrial {
        spin_axis: 1,
        rate,
        nudge: 1.0,
        show: SHOW_W,
        ..boxed(m, a, b, c)
    })
}

fn euler_rate(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let theta = pick(rng, &[2.0, 5.0, 10.0, 30.0, 60.0]);
    let psi = pick(rng, &[0.0, 30.0, 45.0, 90.0]);
    let w1 = pick(rng, &[0.5, 1.0, 2.0]);
    let w2 = pick(rng, &[0.5, 1.0, 3.0]);
    let answer = rotation::euler_rates(theta.to_radians(), psi.to_radians(), &[w1, w2, 0.0]).0;
    let end = if theta <= 5.0 {
        ": the smaller θ, the faster, whatever ω does."
    } else {
        "."
    };
    Question::number(
        format!(
            "A body's Euler angles (z-x-z) are θ = {}° and ψ = {}°, and it turns at ω₁ = {}, ω₂ = {} rad/s in its own \
             axes. How fast is φ changing?",
            sig(theta),
            sig(psi),
            sig(w1),
            sig(w2)
        ),
        answer,
        format!(
            "φ̇ = (ω₁ sin ψ + ω₂ cos ψ)/sin θ = ({} sin {}° + {} cos {}°)/sin {}° = {} rad/s{end}",
            sig(w1),
            sig(psi),
            sig(w2),
            sig(psi),
            sig(theta),
            n3(answer)
        ),
        "rad/s",
    )
}

fn quaternion_angle(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let q0 = pick(rng, &[0.966, 0.866, 0.707, 0.5, 0.259]);
    let answer = (2.0 * q0.acos()).to_degrees();
    Question::number(
        format!(
            "An orientation's unit quaternion has q₀ = {}. Through what angle χ does it turn the body, about its axis?",
            sig(q0)
        ),
        answer,
        format!(
            "q₀ = cos(χ/2), so χ = 2 cos⁻¹ {} = {}°. The other three components are sin(χ/2) times the axis.",
            sig(q0),
            n3(answer)
        ),
        "°",
    )
}

fn cylinder_length(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let r = pick(rng, &[20.0, 30.0, 50.0, 80.0]);
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let length = 3f64.sqrt() * r;
    Question::number(
        format!(
            "A uniform {} kg cylinder is {} mm in radius. How long must it be for its moment across (about a diameter, \
             through its center) to equal its moment along its axis, in mm?",
            sig(m),
            sig(r)
        ),
        length,
        format!(
            "Across, m(3r² + L²)/12; along, ½mr². Equal when 3r² + L² = 6r², L = √3 r = 1.732 × {} = {} mm. Then every \
             axis through G is principal, as for a sphere: no axis is the middle one.",
            sig(r),
            n3(length)
        ),
        "mm",
    )
    .setup(RigidTrial {
        shape: Shape::Cylinder,
        mass: m,
        a: r / 1000.0,
        c: length.round_ties_even() / 1000.0,
        rate: 0.0,
        nudge: 0.0,
        tab: TAB_AXES,
        ..RigidTrial::default()
    })
}

fn momentum_angle(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let (m, a, b, c) = draw_box(rng);
    let moments = cuboid(m, a, b, c).principal().0.map(|v| rounded(v, 3));
    let (i1, i2) = (moments[0], moments[1]);
    let w1 = pick(rng, &[1.0, 2.0, 3.0]);
    let w2 = pick(rng, &[1.0, 2.0, 3.0]);
    let (l1, l2) = (i1 * w1, i2 * w2);
    let angle = (l2.atan2(l1) - w2.atan2(w1)).to_degrees();
    let n = |x: f64| number(x * 1e3, 3);
    Question::number(
        format!(
            "A box with principal moments I₁ = {} and I₂ = {} ×10⁻³ kg·m² turns at ω = ({}, {}, 0) rad/s in its \
             principal axes. By how many degrees does its angular momentum L lean away from ω?",
            n(i1),
            n(i2),
            sig(w1),
            sig(w2)
        ),
        angle.abs(),
        format!(
            "L = Iω = (I₁ω₁, I₂ω₂, 0) = ({}, {}, 0) ×10⁻³: at atan({}/{}) = {}° from axis 1, against ω's atan({}/{}) = \
             {}°: {}° apart. Only about a principal axis are L and ω parallel.",
            n(l1),
            n(l2),
            n(l2),
            n(l1),
            n3(l2.atan2(l1).to_degrees()),
            sig(w2),
            sig(w1),
            n3(w2.atan2(w1).to_degrees()),
            n3(angle.abs())
        ),
        "°",
    )
}

/// How fast a nudge grows about the middle axis, for `t`'s body at its rate (1/s).
fn flip_rate_of(t: &RigidTrial) -> f64 {
    let [i1, i2, i3] = body_of(t).principal().0;
    t.rate * (((i2 - i1) * (i3 - i2)).max(0.0) / (i1 * i3)).sqrt()
}

fn slow_flip_spec(rng: &mut dyn Draw) -> Question<RigidTrial> {
    let rate = pick(rng, &[4.0, 6.0]);
    let most = pick(rng, &[0.5, 0.6]);
    let goal = move |t: &RigidTrial| {
        let yes = |b: bool| if b { "yes" } else { "no" }.to_string();
        vec![
            Requirement {
                wanted: "A box".into(),
                now: t.shape.name().into(),
                met: t.shape == Shape::Cuboid,
                given: false,
            },
            Requirement {
                wanted: "Spun about the middle axis".into(),
                now: yes(t.spin_axis == 1),
                met: t.spin_axis == 1,
                given: false,
            },
            kept("The rate", t.rate, rate, "rad/s"),
            Requirement {
                wanted: "No point mass".into(),
                now: format!("{} kg", sig(t.point)),
                met: t.point == 0.0,
                given: false,
            },
            at_most("The nudge's growth rate λ", flip_rate_of(t), most, "1/s"),
        ]
    };
    let start = RigidTrial {
        rate,
        nudge: 1.0,
        spin_axis: 1,
        show: SHOW_W,
        ..RigidTrial::default()
    };
    Question::spec(
        format!(
            "The box spins at {} rad/s about its middle axis, and a nudge flips it. Change its sides (no point mass, the \
             same rate) until a nudge grows no faster than λ = {} /s.",
            sig(rate),
            sig(most)
        ),
        "λ = ω₀√((I₂ − I₁)(I₃ − I₂)/(I₁I₃)) is small when the middle moment nearly equals one of the others: make two \
         sides nearly equal. 300 × 200 × 198 mm gives λ = 0.373 /s at 6 rad/s; with two sides equal the body is \
         symmetric and its spin about the odd axis is steady."
            .into(),
        start.clone(),
        Box::new(goal),
        RigidTrial { c: 0.198, ..start },
    )
}
