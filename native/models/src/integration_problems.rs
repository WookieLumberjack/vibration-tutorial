//! Numerical integration's practice problems, as `course/integration_trials.py`'s `PROBLEMS`: each question's numbers
//! printed round, its answer worked from them as printed.
//!
//! Working on it: each mirrors its Python line for line, texts included; `tests/problems.rs` holds every one to
//! `tests/golden/integration_problems.json`, made from the Python's draws. A problem's title, hint and figure are the
//! export's (`native/data/integration_page.json`).

use crate::integration::{Model, Scheme, spectral};
use crate::integration_views::{IntegrationTrial, TAB_DAMPING, TAB_PERIOD, TAB_RADIUS};
use crate::oscillator::TWO_PI;
use crate::practice::{Draw, Problem, Question, Requirement, at_most, kept, number, pick, rounded};
use crate::text;

/// The page's problems, in the Python's order.
pub const PROBLEMS: [Problem<IntegrationTrial>; 10] = [
    Problem {
        key: "central-limit",
        make: central_limit,
    },
    Problem {
        key: "average-period",
        make: average_period,
    },
    Problem {
        key: "euler-growth",
        make: euler_growth,
    },
    Problem {
        key: "rk4-damping",
        make: rk4_damping,
    },
    Problem {
        key: "stiff-steps",
        make: stiff_steps,
    },
    Problem {
        key: "halve-step",
        make: halve_step,
    },
    Problem {
        key: "one-step",
        make: one_step,
    },
    Problem {
        key: "stiff-explicit",
        make: stiff_explicit,
    },
    Problem {
        key: "exact-big-step",
        make: exact_big_step,
    },
    Problem {
        key: "step-spec",
        make: step_spec,
    },
];

/// The practice module's `number(x)`: 3 figures.
fn n3(x: f64) -> String {
    number(x, 3)
}

/// The view's `number(x, 6)`, as the prompts print a drawn value.
fn sig(x: f64) -> String {
    text::number(x, 6)
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|s| (*s).to_string()).collect()
}

fn state() -> IntegrationTrial {
    IntegrationTrial::default()
}

fn central_limit(rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    let m = pick(rng, &[0.5, 1.0, 2.0, 5.0]);
    let k = pick(rng, &[100.0, 400.0, 1000.0, 2500.0]);
    let w = (k / m).sqrt();
    let dt = 2.0 / w;
    Question::number(
        format!(
            "A {} kg mass on a {} N/m spring, undamped, stepped by central difference. What is the longest time step \
             that stays stable?",
            sig(m),
            sig(k)
        ),
        1000.0 * dt,
        format!(
            "Central difference is stable while ωΔt ≤ 2. ω = √(k/m) = {} rad/s, so Δt ≤ 2/ω = {} ms: T/π, with T = {} \
             ms.",
            n3(w),
            n3(1000.0 * dt),
            n3(1000.0 * TWO_PI / w)
        ),
        "ms",
    )
    .setup(IntegrationTrial {
        mass: m,
        stiffness: k,
        per_period: 3.2,
        scheme_a: Scheme::Central,
        tab: TAB_RADIUS,
        ..state()
    })
}

fn average_period(rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    let n = pick(rng, &[4.0, 5.0, 8.0, 10.0, 20.0]) as usize;
    let o = TWO_PI / n as f64;
    let error = 100.0 * spectral(Scheme::Average, o, 0.0, -0.1).period_error;
    Question::number(
        format!(
            "Newmark's average acceleration steps an undamped oscillator with {n} steps a period. By how many percent \
             does the period it computes come out long?"
        ),
        error,
        format!(
            "Its amplification matrix turns the motion by θ = 2 arctan(Ω/2) a step, against Ω = ωΔt = 2π/{n} = {}: θ = \
             {}. The period is Ω/θ = {} times the true one, {} % long. (About Ω²/12 = {} % for small steps.)",
            n3(o),
            n3(2.0 * (o / 2.0).atan()),
            number(1.0 + error / 100.0, 4),
            n3(error),
            n3(100.0 * o * o / 12.0)
        ),
        "%",
    )
    .tolerance(0.02)
    .setup(IntegrationTrial {
        per_period: n as f64,
        scheme_a: Scheme::Average,
        scheme_b: Scheme::Central,
        tab: TAB_PERIOD,
        ..state()
    })
}

fn euler_growth(rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    let n = pick(rng, &[20.0, 50.0, 100.0, 200.0]) as usize;
    let o = TWO_PI / n as f64;
    let growth = 100.0 * ((1.0 + o * o).powf(n as f64 / 2.0) - 1.0);
    Question::number(
        format!(
            "Explicit Euler steps an undamped oscillator with {n} steps a period. By how many percent does the \
             amplitude grow over one period?"
        ),
        growth,
        format!(
            "Its amplification matrix I + AΔt has |λ| = ρ = √(1 + Ω²), Ω = 2π/{n} = {}: ρ = {} a step, ρ<sup>{n}</sup> \
             = {} a period, {} % up.",
            n3(o),
            number((1.0 + o * o).sqrt(), 5),
            number(1.0 + growth / 100.0, 4),
            n3(growth)
        ),
        "%",
    )
    .tolerance(0.02)
    .setup(IntegrationTrial {
        per_period: n as f64,
        scheme_a: Scheme::Euler,
        tab: TAB_RADIUS,
        ..state()
    })
}

fn rk4_damping(rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    let n = pick(rng, &[4.0, 5.0, 6.0, 8.0, 10.0]) as usize;
    let o = TWO_PI / n as f64;
    let s = spectral(Scheme::Rk4, o, 0.0, -0.1);
    Question::number(
        format!(
            "Classical Runge–Kutta (RK4) steps an undamped oscillator with {n} steps a period. What damping ratio does \
             the motion it computes have?"
        ),
        100.0 * s.damping,
        format!(
            "Its amplification matrix is the Taylor series of e<sup>AΔt</sup> to Ω⁴/24, Ω = 2π/{n} = {}; its \
             eigenvalues have ρ = {} a step, and ζ̄ = −ln ρ / |ln λ| = {} %: damping nobody put in.",
            n3(o),
            number(s.radius, 5),
            n3(100.0 * s.damping)
        ),
        "%",
    )
    .tolerance(0.03)
    .setup(IntegrationTrial {
        per_period: n as f64,
        scheme_a: Scheme::Rk4,
        tab: TAB_DAMPING,
        ..state()
    })
}

fn stiff_steps(rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    let stiff = pick(rng, &[500.0, 1000.0, 2000.0]);
    let f = Model {
        stiff_hz: stiff,
        ..Model::default()
    }
    .frequencies_hz();
    let (slow, fast) = (rounded(f[0], 3), rounded(f[f.len() - 1], 3));
    let steps = std::f64::consts::PI * fast / slow;
    Question::number(
        format!(
            "A model's modes are at {} Hz and {} Hz. Stepped by central difference, how many steps per period of the \
             {} Hz mode does it need at least to stay stable?",
            n3(slow),
            n3(fast),
            n3(slow)
        ),
        steps,
        format!(
            "The step has to keep ωΔt ≤ 2 for the fastest mode: Δt ≤ 1/(π × {}) = {} ms. The slow mode's period is {} \
             ms, so that's π × {}/{} = {} steps a period, though nothing that matters happens up there.",
            n3(fast),
            n3(1000.0 / (std::f64::consts::PI * fast)),
            n3(1000.0 / slow),
            n3(fast),
            n3(slow),
            n3(steps)
        ),
        "steps",
    )
    .tolerance(0.02)
    .setup(IntegrationTrial {
        stiff_hz: stiff,
        per_period: 50.0,
        scheme_a: Scheme::Central,
        tab: TAB_RADIUS,
        theory: true,
        ..state()
    })
}

fn halve_step(_rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    Question::choice(
        "Central difference with ten steps a period gets the period 1.7 % short. What happens to that error at twenty \
         steps a period?"
            .into(),
        0,
        "It falls about four times, to 0.41 %: central difference is second order, its period error ≈ −(ωΔt)²/24."
            .into(),
        &strings(&[
            "It falls about four times",
            "It halves",
            "It stays about the same",
            "It falls about sixteen times",
        ]),
        &[
            "",
            "Central difference is second order: its period error goes as (ωΔt)², so half the step gives a quarter.",
            "The error depends on the step, as (ωΔt)²/24: half the step, a quarter of the error.",
            "That would be a fourth-order method; central difference is second order.",
        ],
    )
    .predict(IntegrationTrial {
        per_period: 20.0,
        scheme_a: Scheme::Central,
        tab: TAB_PERIOD,
        ..state()
    })
}

fn one_step(_rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    Question::choice(
        "Newmark's average acceleration steps an undamped oscillator one step a period (Δt = T). What does the motion \
         it computes do?"
            .into(),
        0,
        "Its amplitude holds (ρ = 1 at any step: unconditionally stable), but its period is 2.5 times too long, \
         nothing like the oscillator's. Stable is not accurate."
            .into(),
        &strings(&[
            "It keeps its amplitude, with the period far too long",
            "It blows up",
            "It dies away",
            "It follows the true motion closely",
        ]),
        &[
            "",
            "Average acceleration is unconditionally stable: ρ = 1 at any step, for an undamped oscillator.",
            "Average acceleration adds no numerical damping: ρ = 1 at any step.",
            "One step a period can't follow a swing: the scheme's period comes out 2.5 times too long. Stable isn't \
             accurate.",
        ],
    )
    .predict(IntegrationTrial {
        per_period: 1.0,
        scheme_a: Scheme::Average,
        scheme_b: Scheme::Central,
        tab: TAB_RADIUS,
        ..state()
    })
}

fn stiff_explicit(_rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    Question::choice(
        "A light mass on a stiff spring adds a 1049 Hz mode beside the 3.03 Hz one. Stepped by central difference \
         with 500 steps per period of the slow mode, ten times as fine as the trial's, what happens?"
            .into(),
        0,
        "It still blows up: the stiff mode's ωΔt = 4.3 is past central difference's 2. An explicit step is limited by \
         the fastest mode in the model; this one needs over 1000 steps a slow period to stay stable."
            .into(),
        &strings(&[
            "It blows up",
            "It runs, the slow mode accurate",
            "It runs, the stiff mode damped out",
            "It runs, the stiff mode's period wrong",
        ]),
        &[
            "",
            "The slow mode is well resolved, but an explicit step has to keep every mode stable. The stiff one's \
             ωΔt = 4.3 is still past central difference's limit of 2.",
            "Central difference adds no damping: past its limit of ωΔt = 2 a mode grows every step; it isn't damped.",
            "Below ωΔt = 2 it would be; at 4.3 the stiff mode is still unstable and grows every step.",
        ],
    )
    .predict(IntegrationTrial {
        per_period: 500.0,
        stiff_hz: 1000.0,
        scheme_a: Scheme::Central,
        tab: TAB_RADIUS,
        ..state()
    })
}

fn exact_big_step(_rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    Question::choice(
        "The exact (FOH) update steps a free, damped oscillator with two steps a period. How far off are the values \
         it computes at the steps?"
            .into(),
        0,
        "Not at all, round-off aside: e<sup>AΔt</sup> is the oscillator's own free motion over a step, at any Δt. \
         Only a force varying between samples brings in an error."
            .into(),
        &strings(&[
            "They're exact",
            "A few percent",
            "It's unstable at that step",
            "Its period comes out long",
        ]),
        &[
            "",
            "The exact update is the oscillator's own free motion over a step, e<sup>AΔt</sup>, at any Δt: nothing \
             is approximated.",
            "e<sup>AΔt</sup> of a damped oscillator shrinks at any step: it can't be unstable.",
            "That's what an approximate scheme such as average acceleration does at a big step; the exact update has \
             no period error.",
        ],
    )
    .predict(IntegrationTrial {
        per_period: 2.0,
        damping: 0.8,
        scheme_a: Scheme::Foh,
        scheme_b: Scheme::Average,
        tab: TAB_PERIOD,
        ..state()
    })
}

fn step_spec(rng: &mut dyn Draw) -> Question<IntegrationTrial> {
    let stiff = pick(rng, &[500.0, 1000.0, 2000.0]);
    let worst = pick(rng, &[0.5, 1.0, 2.0]); // % period error
    let count = 9990; // np.arange(1, 1000, 0.1): a period's steps, on this grid
    let delta = (1.0 + 0.1) - 1.0; // as NumPy's arange steps
    let steps = |i: usize| 1.0 + i as f64 * delta;
    let meets = |i: usize| 100.0 * spectral(Scheme::Average, TWO_PI / steps(i), 0.0, -0.1).period_error <= worst;
    let (mut lo, mut hi) = (0, count - 1); // the error falls as the steps grow: bisect for the first that meets it
    while lo < hi {
        let mid = (lo + hi) / 2;
        if meets(mid) {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    let fewest = steps(lo);
    let most = (1.25 * fewest).ceil();
    let goal = Box::new(move |t: &IntegrationTrial| -> Vec<Requirement> {
        let f = t.model().frequencies_hz();
        let h = 1.0 / (f[0] * t.per_period);
        let run = t.schemes();
        let rows: Vec<Vec<_>> = run
            .iter()
            .map(|s| f.iter().map(|v| spectral(*s, TWO_PI * v * h, 0.0, t.alpha)).collect())
            .collect();
        let radius = rows
            .iter()
            .flatten()
            .map(|r| r.radius)
            .fold(f64::NEG_INFINITY, f64::max);
        let error = 100.0
            * rows
                .iter()
                .map(|sp| {
                    let e = sp[0].period_error.abs();
                    if e.is_finite() { e } else { f64::INFINITY }
                })
                .fold(f64::NEG_INFINITY, f64::max);
        let mut names: Vec<&str> = Vec::new();
        for s in run {
            if !names.contains(&s.name()) {
                names.push(s.name());
            }
        }
        vec![
            kept("Mass", t.mass, 1.0, "kg"),
            kept("Stiffness", t.stiffness, 400.0, "N/m"),
            kept("Stiff mode", t.stiff_hz, stiff, "Hz"),
            Requirement {
                wanted: "Stepping schemes, not the exact update".into(),
                now: names.join(" and "),
                met: !run.contains(&Scheme::Foh),
                given: false,
            },
            Requirement {
                wanted: "Both schemes stable at both modes (ρ ≤ 1)".into(),
                // ρ to 12 places: an unconditionally stable scheme's is 1 to round-off, either side
                now: format!("ρ = {}", number((radius * 1e12).round() / 1e12, 4)),
                met: radius <= 1.0 + 1e-9,
                given: false,
            },
            at_most("The slow mode's period error", error, worst, "%"),
            at_most("Steps a period", t.per_period, most, ""),
        ]
    });
    Question::spec(
        format!(
            "The 1 kg, 400 N/m oscillator has a stiff {} Hz mode hung from it. Choose the two schemes and the step so \
             that both are stable and get the slow mode's period within {} %, with no more than {most} steps a period \
             (not the exact update: it's a stand-in for a nonlinear model).",
            sig(stiff),
            sig(worst)
        ),
        format!(
            "An explicit scheme needs ωΔt ≤ 2 or so at the stiff mode, hundreds of steps a period, so both have to be \
             implicit. Newmark's average acceleration's period error ≈ (ωΔt)²/12 is under {} % from {} steps a \
             period; {most} steps with it in both slots meet the spec (HHT-α, a little longer, may too).",
            sig(worst),
            n3(fewest)
        ),
        IntegrationTrial {
            stiff_hz: stiff,
            per_period: 50.0,
            scheme_a: Scheme::Central,
            scheme_b: Scheme::Rk4,
            ..state()
        },
        goal,
        IntegrationTrial {
            stiff_hz: stiff,
            per_period: most,
            scheme_a: Scheme::Average,
            scheme_b: Scheme::Average,
            ..state()
        },
    )
}
