//! State-space modes' practice problems, as `course/state_space_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/state_space_problems.json`, made from the Python's draws. A problem's title and hint are the
//! export's (`native/data/state_page.json`).

use crate::bases::TwoMass;
use crate::practice::{Draw, Problem, Question, number, pick};
use crate::state_modes::state_modes;
use crate::state_space_trials::{STATE, STATE_ONE, StateTrial, TAB_MATRICES, TAB_SIZES, UNDAMPED, UNDAMPED_TWO};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<StateTrial>; 3] = [
    Problem {
        key: "damping-ratio",
        make: damping_ratio,
    },
    Problem {
        key: "halving",
        make: halving,
    },
    Problem {
        key: "proportional",
        make: proportional,
    },
];

pub const UNCOUPLES: [&str; 2] = [
    "Yes: they uncouple the dampers too",
    "No: the dampers still couple them",
];

fn n3(x: f64) -> String {
    number(x, 3)
}

fn damping_ratio(rng: &mut dyn Draw) -> Question<StateTrial> {
    let sigma = pick(rng, &[-0.5, -1.0, -2.0, -4.0]);
    let omega = pick(rng, &[10.0, 15.0, 20.0, 30.0]);
    let size = sigma.hypot(omega);
    let zeta = -sigma / size;
    Question::number(
        format!(
            "A mode's eigenvalues are λ = {} ± {}i /s. What is its damping ratio ζ, in %?",
            n3(sigma),
            n3(omega)
        ),
        100.0 * zeta,
        format!(
            "|λ| = √({}² + {}²) = {} rad/s, the mode's undamped-like frequency, and ζ = −σ/|λ| = {}/{} = {} %.",
            n3(sigma),
            n3(omega),
            n3(size),
            n3(-sigma),
            n3(size),
            n3(100.0 * zeta)
        ),
        "%",
    )
}

/// Python's `round(x, 3)`, correctly rounded.
fn round3(x: f64) -> f64 {
    format!("{x:.3}").parse().expect("a number formatted")
}

fn halving(rng: &mut dyn Draw) -> Question<StateTrial> {
    let m2 = pick(rng, &[1.5, 2.0, 3.0]);
    let c = pick(rng, &[1.0, 2.0, 4.0]);
    let s = TwoMass {
        m2,
        c,
        ..TwoMass::default()
    };
    let (mm, cc, kk) = s.matrices();
    let one = &state_modes(&mm, &cc, &kk)[0];
    let sigma = round3(one.sigma());
    let t = 2f64.ln() / -sigma;
    Question::number(
        format!(
            "Two masses, 1 kg and {} kg, with dampers of {} N·s/m. Mode 1's eigenvalues are λ = {} ± {}i /s. Started \
             in that state-space mode alone, how long until its pair's size has halved?",
            n3(m2),
            n3(c),
            n3(sigma),
            number(one.omega(), 4)
        ),
        t,
        format!(
            "Alone, a state-space mode's pair shrinks as e^(σt), whatever the other mode does: it halves when \
             e^(σt) = 1/2, t = ln 2/|σ| = 0.6931/{} = {} s.",
            n3(-sigma),
            n3(t)
        ),
        "s",
    )
    .setup(StateTrial {
        m2,
        c,
        basis: STATE,
        start: Some(STATE_ONE),
        tab: TAB_SIZES,
        ..StateTrial::default()
    })
}

fn proportional(rng: &mut dyn Draw) -> Question<StateTrial> {
    let case = rng.below(3);
    let c = pick(rng, &[1.0, 2.0, 5.0]);
    let base = StateTrial {
        c,
        basis: UNDAMPED,
        start: Some(UNDAMPED_TWO),
        tab: TAB_MATRICES,
        ..StateTrial::default()
    };
    let (setup, about, answer, working) = match case {
        0 => (
            StateTrial { m2: 1.0, ..base },
            "two 1 kg masses, 400 N/m to each wall",
            0,
            "Equal masses and equal walls: symmetry sets all three matrices' directions at ±45°, so the modes of M \
             and K make VᵀCV diagonal too, and T⁻¹AT in the modes of M and K has no coupling.",
        ),
        1 => (
            StateTrial { m2: 2.0, ..base },
            "a 1 kg and a 2 kg mass, 400 N/m to each wall",
            1,
            "Unequal masses turn the modes of M and K away from ±45°, but the dampers are still [[2, −1], [−1, 2]], \
             no mix of M and K: the damping isn't proportional, and VᵀCV keeps a term off its diagonal, and the \
             dampers couple the modes.",
        ),
        _ => (
            StateTrial {
                m2: 1.0,
                k3: 900.0,
                ..base
            },
            "two 1 kg masses, 400 N/m to one wall and 900 N/m to the other",
            1,
            "Unequal walls turn the modes of M and K, and the dampers, [[2, −1], [−1, 2]], don't follow: the damping \
             isn't proportional, and VᵀCV isn't diagonal in them.",
        ),
    };
    let why = [
        if answer == 0 {
            ""
        } else {
            "Only proportional damping (C = αM + βK, say, or a symmetry that fixes all three matrices' directions) \
             is uncoupled by the modes of M and K. Is this?"
        },
        if answer == 1 {
            ""
        } else {
            "Here the damping is proportional: the symmetry that fixes the modes fixes C's directions too."
        },
    ];
    let choices = UNCOUPLES.map(String::from);
    Question::choice(
        format!(
            "Dampers of {} N·s/m sit beside each of the three springs of {about}, 100 N/m between them. Do the modes \
             of M and K uncouple the equations, dampers and all?",
            n3(c)
        ),
        answer,
        working.to_string(),
        &choices,
        &why,
    )
    .setup(setup)
}
