//! Deriving the equations' practice problems, as `course/deriving_trials.py`'s `PROBLEMS`: each question's
//! numbers printed round, its answer worked from them as printed, five on the disc on the block and three on the
//! double pendulum.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/deriving_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/deriving_page.json`).

use std::f64::consts::PI;

use crate::deriving_trials::{DerivingTrial, PENDULUM, TAB_EQUATIONS, TAB_TWO_WAYS};
use crate::disc_block::{DiscBlock, Shape, pull};
use crate::double_pendulum::{Angles, DoublePendulum, matrices, modes};
use crate::practice::{Draw, Problem, Question, number, pick, rounded};
use crate::text;

const TWO_PI: f64 = 2.0 * PI;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<DerivingTrial>; 8] = [
    Problem {
        key: "rolling-mass",
        make: rolling_mass,
    },
    Problem {
        key: "disc-alone",
        make: disc_alone,
    },
    Problem {
        key: "block-holds",
        make: holds,
    },
    Problem {
        key: "contact-force",
        make: contact,
    },
    Problem {
        key: "no-constraints",
        make: no_constraints,
    },
    Problem {
        key: "pendulum-frequency",
        make: equal_frequency,
    },
    Problem {
        key: "pendulum-mass",
        make: cross_mass,
    },
    Problem {
        key: "pendulum-twins",
        make: twins,
    },
];

/// The view's `number(x)`: 3 figures, trailing zeros dropped.
fn sig(x: f64) -> String {
    text::number(x, 3)
}

/// The practice module's `number(x)`: 3 figures, as a question prints it.
fn n3(x: f64) -> String {
    number(x, 3)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn disc(disc: f64, shape: Shape) -> DiscBlock {
    DiscBlock {
        disc,
        shape,
        ..DiscBlock::default()
    }
}

fn shape_drawn(rng: &mut dyn Draw) -> Shape {
    if rng.below(2) != 0 { Shape::Disc } else { Shape::Ring }
}

fn rolling_mass(rng: &mut dyn Draw) -> Question<DerivingTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 4.0]);
    let shape = shape_drawn(rng);
    let beta = shape.spin();
    let entry = m * (1.0 + beta);
    let kind = if shape == Shape::Disc {
        "a uniform disc"
    } else {
        "a thin ring"
    };
    let mut capital = kind.to_string();
    capital[..1].make_ascii_uppercase();
    Question::number(
        format!(
            "{capital} of mass {} kg rolls without slipping on top of a block, its travel along the block s. In the \
             block's x and s, what is M₂₂, the mass matrix's entry for s?",
            sig(m)
        ),
        entry,
        format!(
            "T = ½m₁ẋ² + ½m₂(ẋ + ṡ)² + ½Jθ̇² with θ̇ = ṡ/r, so M₂₂ = m₂ + J/r². For {kind} J = {}m₂r², J/r² = {} \
             kg: M₂₂ = {} kg, whatever r is.",
            if beta == 0.5 { "½" } else { "" },
            n3(beta * m),
            n3(entry)
        ),
        "kg",
    )
    .setup(DerivingTrial {
        disc: m,
        shape,
        tab: TAB_EQUATIONS,
        ..DerivingTrial::default()
    })
}

fn disc_alone(rng: &mut dyn Draw) -> Question<DerivingTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let k = pick(rng, &[100.0, 200.0, 400.0, 800.0]);
    let shape = shape_drawn(rng);
    let p = DiscBlock {
        k2: k,
        ..disc(m, shape)
    };
    let f = p.separate_frequencies().1;
    Question::number(
        format!(
            "A {} kg {} rolls on a block the floor holds still, its axle tied to a post on the block by a {} N/m \
             spring. At what frequency does it roll to and fro?",
            sig(m),
            if shape == Shape::Disc { "disc" } else { "ring" },
            sig(k)
        ),
        f,
        format!(
            "With x held, the second row is (m₂ + J/r²)s̈ + k₂s = 0: m₂ + J/r² = {} kg, so ω = √({}/{}) = {} \
             rad/s, f = {} Hz.",
            n3(m + p.spin()),
            sig(k),
            n3(m + p.spin()),
            n3(TWO_PI * f),
            n3(f)
        ),
        "Hz",
    )
    .setup(DerivingTrial {
        disc: m,
        k2: k,
        shape,
        friction: 0.5,
        pull2: 20.0,
        ..DerivingTrial::default()
    })
}

fn holds(rng: &mut dyn Draw) -> Question<DerivingTrial> {
    let big = pick(rng, &[1.0, 2.0, 4.0]);
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let mu = pick(rng, &[0.05, 0.1, 0.2, 0.3]);
    let k = pick(rng, &[200.0, 400.0, 800.0]);
    let p = DiscBlock {
        block: big,
        disc: m,
        k1: k,
        friction: mu,
        ..DiscBlock::default()
    };
    let reach = rounded(p.sliding() / k, 3);
    Question::number(
        format!(
            "A {} kg block carries a {} kg disc at rest on it, on a floor with μ = {}, tied to the wall by a {} N/m \
             spring. How far from where the spring is slack can it be let go and stay put (mm)?",
            sig(big),
            sig(m),
            sig(mu),
            sig(k)
        ),
        1000.0 * reach,
        format!(
            "The floor pushes up N = (m₁ + m₂)g = {} N and holds with up to μN = {} N. The spring pulls k₁x: it \
             stays while k₁x ≤ μN, x ≤ {}/{} = {} mm.",
            n3(p.normal()),
            n3(p.sliding()),
            n3(p.sliding()),
            sig(k),
            n3(1000.0 * reach)
        ),
        "mm",
    )
    .setup(DerivingTrial {
        block: big,
        disc: m,
        k1: k,
        friction: mu,
        pull1: 1000.0 * reach * 0.95,
        ..DerivingTrial::default()
    })
}

fn contact(rng: &mut dyn Draw) -> Question<DerivingTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let k = pick(rng, &[100.0, 200.0, 400.0]);
    let s = pick(rng, &[10.0, 20.0, 30.0]);
    let p = DiscBlock {
        disc: m,
        k2: k,
        friction: 0.5,
        ..DiscBlock::default()
    };
    let z = [0.0, s / 1000.0, 0.0, 0.0];
    let s_ddot = -k * s / 1000.0 / (m + p.spin());
    let fc = -p.spin() * s_ddot;
    assert!((pull(&p, &z) - m * s_ddot).abs() < 1e-9);
    Question::number(
        format!(
            "A uniform {} kg disc on a block the floor holds still, pulled {} mm along it against a {} N/m axle \
             spring and let go. How hard does the block's top push it along at that instant (N)?",
            sig(m),
            sig(s),
            sig(k)
        ),
        fc.abs(),
        format!(
            "The disc's spin: Jθ̈ = −F<sub>t</sub>r with θ̈ = s̈/r, so F<sub>t</sub> = −(J/r²)s̈. Its travel: \
             (m₂ + J/r²)s̈ = −k₂s, s̈ = −{} × {}/{} = {} m/s². So |F<sub>t</sub>| = {} × {} = {} N, forward.",
            sig(k),
            n3(s / 1000.0),
            n3(m + p.spin()),
            n3(s_ddot),
            n3(p.spin()),
            n3(-s_ddot),
            n3(fc.abs())
        ),
        "N",
    )
    .setup(DerivingTrial {
        disc: m,
        k2: k,
        friction: 0.5,
        pull2: s,
        tab: TAB_TWO_WAYS,
        ..DerivingTrial::default()
    })
}

fn no_constraints(_rng: &mut dyn Draw) -> Question<DerivingTrial> {
    Question::choice(
        "Writing the disc on the block's equations by Lagrange in x and s, which of these forces must you work out \
         along the way?"
            .into(),
        0,
        "None of them. The contact force at the disc's foot does no work (rolling, the foot doesn't slide), and the \
         floor's push up and the weights do none either (nothing moves up or down): only the friction under the \
         block, which does, comes in, as the generalized force Q = (F, 0)."
            .into(),
        &strings(&[
            "None of them",
            "The contact force at the disc's foot",
            "The floor's push up on the block",
            "Both of those",
        ]),
        &[
            "",
            "The free-body diagrams need it, as an unknown to eliminate. Lagrange doesn't: it does no work, since \
             the disc's foot doesn't slide on the block.",
            "It does no work, since the block doesn't move up or down, so it never appears (it does set the \
             friction μN, but that's the floor's friction, not N, coming in).",
            "Neither does any work in a motion the coordinates allow, so neither appears.",
        ],
    )
}

fn equal_frequency(rng: &mut dyn Draw) -> Question<DerivingTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0]);
    let l = pick(rng, &[0.25, 0.5, 1.0]);
    let p = DoublePendulum {
        upper: m,
        lower: m,
        upper_length: l,
        lower_length: l,
        ..DoublePendulum::default()
    };
    let slow = modes(&p, Angles::Absolute)[0].frequency;
    Question::number(
        format!(
            "A double pendulum has two {} kg bobs on light rods {} m long. At what frequency is its slower \
             small-swing mode?",
            sig(m),
            sig(l)
        ),
        slow,
        format!(
            "M = mL²[[2, 1], [1, 1]] and K = mgL diag(2, 1), so det(K − ω²M) = 0 gives ω² = (2 ∓ √2)g/L. The \
             slower: ω = √({} × 9.81/{}) = {} rad/s, f = {} Hz.",
            n3(2.0 - 2f64.sqrt()),
            sig(l),
            n3(TWO_PI * slow),
            n3(slow)
        ),
        "Hz",
    )
    .setup(DerivingTrial {
        system: PENDULUM,
        upper: m,
        lower: m,
        upper_length: l,
        lower_length: l,
        ..DerivingTrial::default()
    })
}

fn cross_mass(rng: &mut dyn Draw) -> Question<DerivingTrial> {
    let m2 = pick(rng, &[0.5, 1.0, 2.0, 3.0]);
    let a = pick(rng, &[0.3, 0.5, 0.8]);
    let b = pick(rng, &[0.2, 0.4, 0.6]);
    let p = DoublePendulum {
        upper: 1.0,
        lower: m2,
        upper_length: a,
        lower_length: b,
        ..DoublePendulum::default()
    };
    let entry = matrices(&p, Angles::Absolute).m[0][1];
    Question::number(
        format!(
            "A double pendulum's lower bob is {} kg, its rods {} m (upper) and {} m (lower). In the rods' angles \
             from the vertical, what is M₁₂, the mass matrix's coupling term?",
            sig(m2),
            sig(a),
            sig(b)
        ),
        entry,
        format!(
            "T's cross term is m<sub>2</sub>L<sub>1</sub>L<sub>2</sub> cos(θ<sub>1</sub> − θ<sub>2</sub>) \
             θ̇<sub>1</sub>θ̇<sub>2</sub>, cos → 1 at rest: M₁₂ = {} × {} × {} = {} kg·m².",
            sig(m2),
            sig(a),
            sig(b),
            n3(entry)
        ),
        "kg·m²",
    )
    .setup(DerivingTrial {
        system: PENDULUM,
        lower: m2,
        upper_length: a,
        lower_length: b,
        tab: TAB_EQUATIONS,
        ..DerivingTrial::default()
    })
}

fn twins(_rng: &mut dyn Draw) -> Question<DerivingTrial> {
    Question::choice(
        "Two double pendulums are let go at 120° and 150°, the second's lower rod a millionth of a radian further \
         over. Ten seconds later, how do their motions compare?"
            .into(),
        0,
        "They're wholly different: from that high the motion is chaotic, and the difference doubles about every \
         third of a second, past a radian within ten seconds."
            .into(),
        &strings(&[
            "Wholly different",
            "Still a millionth of a radian apart",
            "About a thousandth of a radian apart",
            "Identical: the equations are deterministic",
        ]),
        &[
            "",
            "That's how a linear system behaves, a small difference staying small. From 120° the motion is \
             chaotic: the difference doubles about every third of a second.",
            "Doubling every third of a second for ten seconds is about thirty doublings, a billion times over: past \
             a radian.",
            "Deterministic, yes, but the starts differ by a millionth of a radian, and chaos makes that grow \
             exponentially.",
        ],
    )
    .predict(DerivingTrial {
        system: PENDULUM,
        pull1: 120.0,
        pull2: 150.0,
        tab: TAB_TWO_WAYS,
        ..DerivingTrial::default()
    })
}
