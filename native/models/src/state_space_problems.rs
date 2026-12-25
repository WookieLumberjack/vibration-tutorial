//! State-space modes' practice problems, as `course/state_space_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/state_space_problems.json`, made from the Python's draws. A problem's title and hint are the
//! export's (`native/data/state_page.json`).

use crate::bases::TwoMass;
use crate::practice::{Draw, Problem, Question, number, pick, rounded};
use crate::state_modes::state_modes;
use crate::state_space_trials::{STATE, STATE_ONE, StateTrial, TAB_MATRICES, TAB_SIZES, UNDAMPED, UNDAMPED_TWO};

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<StateTrial>; 6] = [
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
    Problem { key: "lag", make: lag },
    Problem {
        key: "swings-to-halve",
        make: swings_to_halve,
    },
    Problem {
        key: "overdamped-zeta",
        make: overdamped_zeta,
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

fn lag(rng: &mut dyn Draw) -> Question<StateTrial> {
    let c = pick(rng, &[2.0, 5.0, 10.0]);
    let m2 = pick(rng, &[1.5, 2.0, 3.0]);
    let s = TwoMass {
        m2,
        c,
        ..TwoMass::default()
    };
    let (mm, cc, kk) = s.matrices();
    let one = &state_modes(&mm, &cc, &kk)[0];
    let ratio = one.shape[1] / one.shape[0];
    let (a, b) = (rounded(ratio.re, 3), rounded(-ratio.im, 3)); // as printed
    let lag = b.atan2(a).to_degrees();
    Question::number(
        format!(
            "Two masses, 1 kg and {} kg, with dampers of {} N·s/m beside the springs. Mode 1's shape, scaled so m₁'s \
             part is 1, is ψ = (1, {} − {}i). By how many degrees does m₂ lag m₁?",
            n3(m2),
            n3(c),
            n3(a),
            n3(b)
        ),
        lag,
        format!(
            "Each mass moves as the real part of its ψ times e^(λt): m₂'s part, {} − {}i, sits arctan({}/{}) = {}° \
             behind m₁'s 1, so m₂ reaches its peak that much later in each swing. A real shape would have no \
             imaginary part, and no lag.",
            n3(a),
            n3(b),
            n3(b),
            n3(a),
            n3(lag)
        ),
        "°",
    )
    .tolerance(0.03)
    .setup(StateTrial {
        m2,
        c,
        basis: STATE,
        start: Some(STATE_ONE),
        tab: TAB_MATRICES,
        ..StateTrial::default()
    })
}

fn swings_to_halve(rng: &mut dyn Draw) -> Question<StateTrial> {
    let sigma = pick(rng, &[-0.5, -1.0, -2.0]);
    let omega = pick(rng, &[10.0, 15.0, 20.0, 30.0]);
    let t = 2f64.ln() / -sigma;
    let hz = omega / (2.0 * std::f64::consts::PI);
    let swings = t * omega / (2.0 * std::f64::consts::PI);
    Question::number(
        format!(
            "A mode's eigenvalues are λ = {} ± {}i /s. Started in it alone, how many swings does it make before its \
             size has halved?",
            n3(sigma),
            n3(omega)
        ),
        swings,
        format!(
            "Its size halves in t = ln 2/|σ| = 0.6931/{} = {} s, and it swings at ω/2π = {} Hz, so {} × {} = {} \
             swings: the real part sets how fast it dies, the imaginary part how fast it turns.",
            n3(-sigma),
            n3(t),
            n3(hz),
            n3(t),
            n3(hz),
            n3(swings)
        ),
        "",
    )
    .tolerance(0.03)
}

fn overdamped_zeta(rng: &mut dyn Draw) -> Question<StateTrial> {
    let fast = pick(rng, &[-30.0, -40.0, -60.0]);
    let slow = pick(rng, &[-5.0, -10.0, -15.0]);
    let wn = (fast * slow).sqrt();
    let zeta = -(fast + slow) / (2.0 * wn);
    Question::number(
        format!(
            "Strong dampers have stopped a mode swinging: its two eigenvalues are real, λ<sub>a</sub> = {} and \
             λ<sub>b</sub> = {} /s. Read as one oscillator's pair, what is its damping ratio ζ?",
            n3(slow),
            n3(fast)
        ),
        zeta,
        format!(
            "A pair's product is ω<sub>n</sub>² and its sum −2ζω<sub>n</sub>, real or not: ω<sub>n</sub> = √({} × \
             {}) = {} rad/s, and ζ = {}/(2 × {}) = {}. Over 1, as an overdamped mode's must be: it slides home \
             without turning.",
            n3(slow),
            n3(fast),
            n3(wn),
            n3(-(fast + slow)),
            n3(wn),
            n3(zeta)
        ),
        "",
    )
    .tolerance(0.03)
}
